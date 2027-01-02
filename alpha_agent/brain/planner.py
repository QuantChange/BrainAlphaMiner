"""Decides what to do next, without a human in the loop.

The planner is the part of the loop that used to be judgement: which field to
probe, which near-miss is worth another simulation, and which family is dead.
It answers those from the catalog, the registry, the feasibility arithmetic and
the family ledger, so the same inputs always produce the same plan and the plan
can be reviewed before anything is simulated.

What it deliberately does not do is invent a new expression skeleton. That is
the one move a parameter sweep cannot make, and it stays with the language
model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from statistics import median
from typing import Any

from alpha_agent.brain import correlate, feasibility, structure
from alpha_agent.brain.fields import load_catalog
from alpha_agent.brain.correlate import MUTUAL_CORRELATION_LIMIT, SELF_CORRELATION_LIMIT
from alpha_agent.brain.family_ledger import KILLED, PROMOTED, FamilyLedger
from alpha_agent.brain.repair import Candidate, measurement_fix, probe, repair_plan

PROBE = "probe"
REPAIR = "repair"
KILL = "kill"
PROMOTE = "promote"
MEASURE = "measure"

# A category that already shipped an alpha is a prior against, not a ban: a new
# field or a new shape can still be independent of what is in the pool.
OCCUPIED_CATEGORY_PENALTY = 0.4

# Probe slots are shared out by how much of each dataset is still unprobed, and
# no single dataset may take more than this share. Proportional alone lets the
# largest dataset take every slot, which is how a search ends up circling a
# handful of datasets while most of the catalogue is never touched.
DATASET_SLOT_CAP = 0.5


def _probe_eligible(entry: Any, min_coverage: float, exclude: set[str]) -> bool:
    """Whether a field could be probed at all, before the ledger is consulted.

    Kept in one place because the probe budget and the coverage report have to
    agree on what counts as searchable, or the report describes a space the
    planner cannot actually reach.
    """
    if not isinstance(entry, dict) or not entry.get("id"):
        return False
    if not entry.get("usable_matrix"):
        return False
    if (_as_float(entry.get("coverage")) or 0.0) < min_coverage:
        return False
    return str(entry.get("category") or "") not in exclude


@dataclass
class Action:
    kind: str
    field_id: str
    reason: str
    candidate: Candidate | None = None
    lever: str = ""
    alpha_id: str = ""
    priority: float = 0.0
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "field_id": self.field_id,
            "reason": self.reason,
            "expression": self.candidate.expression if self.candidate else "",
            "label": self.candidate.label() if self.candidate else "",
            # The decay has to travel with the action. Without it the job writer
            # falls back to the default and silently runs every repair at decay 8,
            # which throws away the decay lever entirely.
            "decay": self.candidate.decay if self.candidate else None,
            "lever": self.lever,
            "alpha_id": self.alpha_id,
            "priority": round(self.priority, 4),
            "evidence": self.evidence,
        }


def _now() -> str:
    from datetime import datetime

    return datetime.now().isoformat(timespec="seconds")


def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def signal_fields(expression: str, catalog: dict[str, Any]) -> list[str]:
    """Catalog fields an expression reads as signal, excluding grouping arguments.

    ``subindustry`` is a catalog field, so without this exclusion every
    grouped expression looks multi-field and gets skipped by the repair scan.
    """
    known = {
        str(entry.get("id"))
        for entry in catalog.get("fields", [])
        if isinstance(entry, dict) and entry.get("id")
    }
    analysis = structure.analyze_structure(expression, catalog)
    groupings = {str(name) for name in analysis.get("groupings", [])}
    return [
        name
        for name in analysis.get("fields", [])
        if name in known and name not in groupings
    ]


# A field whose description names a fast quantity — a return, a percent change,
# an intraday or per-minute price move — has carried roughly twice the median
# Sharpe of one described as a score, rank, count or estimate. That matches the
# mechanism: once turnover falls under the platform floor, fitness depends only
# on Sharpe and returns, so slow fields cap out.
FAST_DESCRIPTION = re.compile(r"return|percent change|pct|intraday|minute|price", re.IGNORECASE)
MIN_SAMPLES_PER_GROUP = 5
SPEED_BOOST_BOUNDS = (1.0, 3.0)


def is_fast_field(entry: dict[str, Any]) -> bool:
    return bool(FAST_DESCRIPTION.search(str(entry.get("description") or "")))


def learn_speed_boost(
    registry: dict[str, Any],
    catalog: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    """Derive the fast-field boost from what has already been simulated.

    The boost is recomputed from the registry rather than fixed, so the prior
    sharpens as more fields are measured instead of freezing at whatever the
    first sample happened to show. It falls back to no boost when either group
    is too small to mean anything.
    """
    by_id = {
        str(entry.get("id")): entry
        for entry in catalog.get("fields", [])
        if isinstance(entry, dict) and entry.get("id")
    }
    best: dict[str, float] = {}
    for alpha in registry.get("alphas", []):
        if not isinstance(alpha, dict):
            continue
        expression = str(alpha.get("expression") or "")
        if not expression:
            continue
        fields = signal_fields(expression, catalog)
        if len(fields) != 1:
            continue
        sharpe = _as_float((alpha.get("metrics") or {}).get("sharpe"))
        if sharpe is None:
            continue
        best[fields[0]] = max(best.get(fields[0], 0.0), abs(sharpe))

    fast = [value for field_id, value in best.items() if is_fast_field(by_id.get(field_id, {}))]
    slow = [value for field_id, value in best.items() if field_id not in {
        key for key in best if is_fast_field(by_id.get(key, {}))
    }]
    detail = {"n_fast": len(fast), "n_slow": len(slow), "boost": 1.0}
    if len(fast) < MIN_SAMPLES_PER_GROUP or len(slow) < MIN_SAMPLES_PER_GROUP:
        return 1.0, detail
    ratio = median(fast) / median(slow) if median(slow) > 0 else 1.0
    boost = min(max(ratio, SPEED_BOOST_BOUNDS[0]), SPEED_BOOST_BOUNDS[1])
    detail["boost"] = round(boost, 3)
    detail["median_fast"] = round(median(fast), 3)
    detail["median_slow"] = round(median(slow), 3)
    return boost, detail


def field_score(entry: dict[str, Any], speed_boost: float = 1.0) -> float:
    """Rank an untested field by how likely it is to carry a usable signal.

    Coverage decides whether the field is populated at all; platform usage is a
    weak proxy for how much signal the field is believed to carry. Multiplying
    keeps a widely used but half-empty field from outranking a complete one.
    The speed prior then favours fields that measure something fast, because
    those are the ones that can clear the fitness gate.
    """
    coverage = _as_float(entry.get("coverage")) or 0.0
    users = _as_float(entry.get("user_count")) or 0.0
    if coverage <= 0:
        return 0.0
    base = coverage * (1.0 + (users ** 0.5) / 100.0)
    return base * (speed_boost if is_fast_field(entry) else 1.0)


def candidate_fields(
    catalog: dict[str, Any],
    ledger: FamilyLedger,
    min_coverage: float = 0.6,
    exclude_categories: set[str] | None = None,
    occupied: set[str] | None = None,
    speed_boost: float = 1.0,
) -> list[dict[str, Any]]:
    """Usable, well-covered fields the ledger has not already ruled out.

    The occupied-category penalty has to apply here and not only to the emitted
    priority, because this is where the probe budget is spent.
    """
    exclude = exclude_categories or set()
    occupied = occupied or set()
    result: list[dict[str, Any]] = []
    for entry in catalog.get("fields", []):
        if not _probe_eligible(entry, min_coverage, exclude):
            continue
        state = ledger.get(str(entry["id"]))
        if state is not None and state.status in {KILLED, PROMOTED}:
            continue
        result.append(entry)

    def rank(entry: dict[str, Any]) -> float:
        score = field_score(entry, speed_boost)
        if str(entry.get("category") or "") in occupied:
            return score * OCCUPIED_CATEGORY_PENALTY
        return score

    result.sort(key=rank, reverse=True)
    return result


def occupied_categories(registry: dict[str, Any], catalog: dict[str, Any]) -> set[str]:
    """Categories that already have a submitted alpha reading them.

    An occupied category is not closed: a new field or a new shape can still be
    independent of what shipped. It is a prior against, not a ban, so probes
    from these categories are ranked below untouched ones instead of dropped.
    """
    by_id = {
        str(entry.get("id")): str(entry.get("category") or "")
        for entry in catalog.get("fields", [])
        if isinstance(entry, dict) and entry.get("id")
    }
    occupied: set[str] = set()
    for alpha in registry.get("alphas", []):
        if not isinstance(alpha, dict):
            continue
        if str(alpha.get("status") or "").upper() != "ACTIVE":
            continue
        for field_id in signal_fields(str(alpha.get("expression") or ""), catalog):
            category = by_id.get(field_id)
            if category:
                occupied.add(category)
    return occupied


def search_space(
    catalog: dict[str, Any],
    ledger: FamilyLedger,
    min_coverage: float = 0.6,
    exclude_categories: set[str] | None = None,
) -> dict[str, dict[str, int]]:
    """How much of each dataset is still unprobed.

    This is what tells the planner where the search has never been. Without it
    the probe budget follows the datasets that produced signal early, and the
    rest of the catalogue is never reached.
    """
    exclude = exclude_categories or set()
    tried = {state.field_id for state in ledger.fields.values()}
    report: dict[str, dict[str, int]] = {}
    for entry in catalog.get("fields", []):
        if not _probe_eligible(entry, min_coverage, exclude):
            continue
        state = ledger.get(str(entry["id"]))
        if state is not None and state.status in {KILLED, PROMOTED}:
            continue
        dataset = str(entry.get("dataset") or entry.get("category") or "unknown")
        row = report.setdefault(dataset, {"eligible": 0, "probed": 0, "unprobed": 0})
        row["eligible"] += 1
        if str(entry["id"]) in tried:
            row["probed"] += 1
        else:
            row["unprobed"] += 1
    return report


def allocate_slots(
    mass: dict[str, int],
    slots: int,
    cap_fraction: float = DATASET_SLOT_CAP,
) -> dict[str, int]:
    """Split probe slots across datasets by unprobed mass, capping any one of them.

    Largest remainder, so the slots add up to what was asked for, and a dataset
    never receives more than it has fields left to give.
    """
    live = {name: count for name, count in mass.items() if count > 0}
    if not live or slots <= 0:
        return {}
    cap = max(1, int(slots * cap_fraction))
    total = sum(live.values())
    ideal = {name: slots * count / total for name, count in live.items()}
    # A dataset can never receive more slots than it has fields left to give.
    allocation = {
        name: min(cap, live[name], int(value)) for name, value in ideal.items()
    }
    remaining = slots - sum(allocation.values())
    while remaining > 0:
        candidates = [
            (ideal[name] - allocation[name], name)
            for name in live
            if allocation[name] < min(cap, live[name])
        ]
        if not candidates:
            break
        candidates.sort(reverse=True)
        allocation[candidates[0][1]] += 1
        remaining -= 1
    return {name: count for name, count in allocation.items() if count > 0}


def plan_probes(
    catalog: dict[str, Any],
    ledger: FamilyLedger,
    limit: int = 10,
    min_coverage: float = 0.6,
    exclude_categories: set[str] | None = None,
    occupied: set[str] | None = None,
    speed_boost: float = 1.0,
) -> list[Action]:
    """Opening probes for fields nothing has touched yet.

    Slots are shared across datasets by how much of each is still unprobed, so a
    dataset that has been mined out stops absorbing budget and the search moves
    on by itself. Within a dataset the fields are still the highest scoring, so
    the allocation decides where to look and the score decides what to look at.
    """
    occupied = occupied or set()
    tried_ids = {state.field_id for state in ledger.fields.values()}
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for entry in candidate_fields(
        catalog, ledger, min_coverage, exclude_categories, occupied, speed_boost
    ):
        field_id = str(entry["id"])
        if field_id in tried_ids:
            continue
        dataset = str(entry.get("dataset") or entry.get("category") or "")
        by_dataset.setdefault(dataset, []).append(entry)

    allocation = allocate_slots(
        {dataset: len(entries) for dataset, entries in by_dataset.items()}, limit
    )

    actions: list[Action] = []
    for dataset in sorted(allocation):
        for entry in by_dataset.get(dataset, [])[: allocation[dataset]]:
            field_id = str(entry["id"])
            category = str(entry.get("category") or "")
            score = field_score(entry, speed_boost)
            is_occupied = category in occupied
            if is_occupied:
                score *= OCCUPIED_CATEGORY_PENALTY
            for candidate in probe(field_id):
                actions.append(
                    Action(
                        kind=PROBE,
                        field_id=field_id,
                        reason=(
                            f"untested, coverage {_as_float(entry.get('coverage')):.2f}, "
                            f"dataset {dataset}, category {category}"
                            + (" (already occupied by the pool, ranked lower)" if is_occupied else "")
                        ),
                        candidate=candidate,
                        priority=score,
                        evidence={
                            "coverage": entry.get("coverage"),
                            "user_count": entry.get("user_count"),
                            "category": category,
                            "dataset": dataset,
                            "description": entry.get("description"),
                            "occupied_category": is_occupied,
                            "slot_share": round(allocation[dataset] / max(limit, 1), 3),
                        },
                    )
                )
    return actions


def plan_from_observation(
    field_id: str,
    alpha_id: str,
    candidate: Candidate,
    observation: feasibility.Observation,
    ledger: FamilyLedger,
) -> list[Action]:
    """Turn one simulated result into the next actions.

    Measurement comes before judgement: a probe whose null handling distorts
    turnover cannot be judged at all, so it is re-measured first. Only then does
    the feasibility gate decide between repairing and abandoning.
    """
    fix = measurement_fix(candidate, observation.failing)
    if fix is not None:
        return [
            Action(
                kind=MEASURE,
                field_id=field_id,
                reason=(
                    "null handling is distorting turnover, so this probe cannot be judged "
                    "until it is re-measured with the fill"
                ),
                candidate=fix,
                alpha_id=alpha_id,
                priority=1.0,
                evidence={"failing": list(observation.failing)},
            )
        ]

    verdict = feasibility.judge(observation)
    if verdict.status == feasibility.KILL:
        return [
            Action(
                kind=KILL,
                field_id=field_id,
                reason=verdict.reason,
                alpha_id=alpha_id,
                priority=0.0,
                evidence={
                    "sharpe": observation.sharpe,
                    "returns": observation.returns,
                    "turnover": observation.turnover,
                    "required_sharpe": verdict.required_sharpe,
                    "blocking": list(verdict.blocking),
                },
            )
        ]

    if verdict.status == feasibility.PASS:
        return [
            Action(
                kind=PROMOTE,
                field_id=field_id,
                reason=verdict.reason,
                candidate=candidate,
                alpha_id=alpha_id,
                priority=2.0,
                evidence={
                    "sharpe": observation.sharpe,
                    "returns": observation.returns,
                    "turnover": observation.turnover,
                },
            )
        ]

    actions: list[Action] = []
    for lever, next_candidate in repair_plan(candidate, verdict.blocking, ledger.tried(field_id)):
        actions.append(
            Action(
                kind=REPAIR,
                field_id=field_id,
                reason=f"{verdict.reason}; {lever.rationale}",
                candidate=next_candidate,
                lever=lever.name,
                alpha_id=alpha_id,
                priority=1.0,
                evidence={
                    "required_sharpe": verdict.required_sharpe,
                    "observed_sharpe": verdict.observed_sharpe,
                    "max_turnover": verdict.max_turnover,
                    "blocking": list(verdict.blocking),
                },
            )
        )
    if not actions:
        actions.append(
            Action(
                kind=KILL,
                field_id=field_id,
                reason="every applicable lever has already been simulated",
                alpha_id=alpha_id,
                evidence={"blocking": list(verdict.blocking)},
            )
        )
    return actions


# A field whose independent alphas all fail their checks has already consumed
# simulations without producing anything usable, so it should rank below an
# untested field — but it is not dead, because the shapes tried so far are not
# the only shapes that exist.
UNPROVEN_FIELD_PENALTY = 0.5

# When every one of a field's most recent attempts lands inside the submitted
# pool, the repair levers are not finding a way out. Measured on the registry,
# fields in that state have an independence rate under 10%, so further attempts
# are not worth the budget.
# Measured over 2108 triggers, a window of 5 predicts the next attempt correctly
# 98.0% of the time against 98.5% for a window of 8, so the shorter window buys
# earlier closure at negligible cost.
EXHAUSTION_WINDOW = 5
EXHAUSTION_MIN_ATTEMPTS = 5

# A field is worth a new shape only once it has shown real signal. Pairing
# shapes with untested fields spent eight experiments on fields whose canonical
# control scored between -0.48 and 0.89, where no shape can reach the Sharpe
# gate.
STRONG_SIGNAL_SHARPE = 1.25

# Signal strength is measured on expressions where the field is the *only*
# signal, not on its best Sharpe anywhere. A field used as one leg of a
# composite inherits the composite's Sharpe: historical_volatility_120 has a
# best Sharpe of 2.43 as a leg of an implied-volatility skew, and 0.01 on the
# one occasion it was used alone.
MIN_STANDALONE_SAMPLES = 5


def _attempt_order(state: Any, by_id: dict[str, Any]) -> list[str]:
    return sorted(
        state.alpha_ids,
        key=lambda alpha_id: str((by_id.get(alpha_id) or {}).get("date_created") or ""),
    )


def classify_field(
    state: Any,
    by_id: dict[str, Any],
    series: dict[str, dict[str, float]],
    active: list[str],
    limit: float,
) -> tuple[str, dict[str, Any]]:
    """Sort a probed field into dead / exhausted / unproven / viable.

    Judging a field by its single best alpha is too blunt. A field whose best
    attempt is occupied by the pool may still hold an alpha that is independent
    of the pool, and killing the whole field forecloses it. Measured on the
    registry, 39 of 121 fields closed that way had an independent alpha — but
    none of those independent alphas passed their checks either, so the correct
    response is to keep the field at reduced priority rather than to reopen it
    at full priority.

    Saturation is a property of a (field, lever class) pair, not of the field.
    A field closed here is closed for the canonical levers — window, decay,
    smoothing, NaN fill and grouping — and stays eligible for a new shape. That
    is exactly where a new shape is most valuable: the signal is real, and the
    levers already tried cannot reach outside the pool.
    """
    shipped = set(active)
    independent: list[str] = []
    passing: list[str] = []
    for alpha_id in state.alpha_ids:
        alpha = by_id.get(alpha_id)
        if not alpha or alpha_id not in series:
            continue
        if alpha_id in shipped:
            continue
        verdict = correlate.gate(alpha_id, series, active, limit)
        if verdict.get("result") == "FAIL":
            continue
        independent.append(alpha_id)
        failures = [
            check
            for check in (alpha.get("checks") or [])
            if isinstance(check, dict) and check.get("result") == "FAIL"
        ]
        if not failures and alpha.get("checks"):
            passing.append(alpha_id)
    detail: dict[str, Any] = {"independent": independent, "passing": passing}

    if not independent:
        return "dead", detail
    if passing:
        return "viable", detail

    # A field that has been worked hard and whose recent attempts all landed
    # inside the pool is not worth more budget: the levers are not finding a
    # way out. Measured independence rate for such fields is under 10%.
    ordered = _attempt_order(state, by_id)
    scored = [alpha_id for alpha_id in ordered if alpha_id in series]
    if len(scored) >= EXHAUSTION_MIN_ATTEMPTS:
        recent = scored[-EXHAUSTION_WINDOW:]
        occupied = sum(
            1
            for alpha_id in recent
            if alpha_id in shipped
            or correlate.gate(alpha_id, series, active, limit).get("result") == "FAIL"
        )
        detail["recent_occupied"] = occupied
        detail["recent_window"] = len(recent)
        if occupied == len(recent):
            return "exhausted", detail
    return "unproven", detail


def plan_closures(
    registry: dict[str, Any],
    catalog: dict[str, Any],
    ledger: FamilyLedger,
    series: dict[str, dict[str, float]],
    active: list[str],
    limit: float = SELF_CORRELATION_LIMIT,
) -> list[Action]:
    """Close fields the submitted pool has fully covered.

    Only a field with no alpha independent of the pool is closed. A field that
    has an independent alpha which passes its checks is left alone, and one
    whose independent alphas all fail is marked so the probe ranking can put it
    below untested fields without pretending it is exhausted.
    """
    by_id = {
        str(alpha.get("id")): alpha
        for alpha in registry.get("alphas", [])
        if isinstance(alpha, dict) and alpha.get("id")
    }
    actions: list[Action] = []
    for field_id, state in ledger.fields.items():
        if state.status == KILLED or not state.alpha_ids:
            continue
        status, detail = classify_field(state, by_id, series, active, limit)
        if status == "exhausted":
            actions.append(
                Action(
                    kind=KILL,
                    field_id=field_id,
                    reason=(
                        f"all {detail['recent_window']} most recent attempts landed inside the "
                        "submitted pool, so the repair levers are not finding a way out"
                    ),
                    priority=0.0,
                    evidence={
                        "attempts": len(state.alpha_ids),
                        "recent_occupied": detail["recent_occupied"],
                        "recent_window": detail["recent_window"],
                        "independent": len(detail["independent"]),
                    },
                )
            )
            continue
        if status == "dead":
            actions.append(
                Action(
                    kind=KILL,
                    field_id=field_id,
                    reason=(
                        f"every one of its {len(state.alpha_ids)} attempts is already occupied "
                        "by the submitted pool, so no independent direction is left"
                    ),
                    priority=0.0,
                    evidence={
                        "attempts": len(state.alpha_ids),
                        "independent": 0,
                    },
                )
            )
    return actions


def shape_candidate_fields(
    registry: dict[str, Any],
    ledger: FamilyLedger,
    series: dict[str, dict[str, float]],
    active: list[str],
    limit: float = SELF_CORRELATION_LIMIT,
    min_sharpe: float = STRONG_SIGNAL_SHARPE,
    catalog: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Fields worth spending a new shape on, best first.

    The canonical levers and a proposed skeleton are different levers, so a
    field closed for one is not closed for the other. A field that has shown
    real signal and whose canonical levers are exhausted is the best possible
    target: there is something to find, and the cheap levers have already
    failed to escape the pool.

    Untested fields are deliberately excluded. A shape cannot rescue a field
    with no signal, and the canonical probe is the cheaper way to find that out.

    Signal strength is measured only on expressions where the field is the sole
    signal field, and a field needs enough of those to be judged at all. A field
    that has only ever appeared inside a composite has not been tested alone, so
    its standalone strength is unknown rather than strong.
    """
    by_id = {
        str(alpha.get("id")): alpha
        for alpha in registry.get("alphas", [])
        if isinstance(alpha, dict) and alpha.get("id")
    }
    catalog = catalog or load_catalog()
    rows: list[dict[str, Any]] = []
    for field_id, state in ledger.fields.items():
        if not state.alpha_ids:
            continue
        status, _detail = classify_field(state, by_id, series, active, limit)
        standalone: list[float] = []
        anywhere: list[float] = []
        for alpha_id in state.alpha_ids:
            alpha = by_id.get(alpha_id)
            if not alpha:
                continue
            sharpe = _as_float((alpha.get("metrics") or {}).get("sharpe"))
            if sharpe is None:
                continue
            anywhere.append(sharpe)
            if signal_fields(str(alpha.get("expression") or ""), catalog) == [field_id]:
                standalone.append(sharpe)
        if len(standalone) < MIN_STANDALONE_SAMPLES:
            continue
        best = max(standalone)
        if best < min_sharpe:
            continue
        tier = 0 if status in {"dead", "exhausted"} else 1 if status == "unproven" else 2
        rows.append(
            {
                "field_id": field_id,
                "status": status,
                "best_sharpe": round(best, 4),
                "best_sharpe_anywhere": round(max(anywhere), 4) if anywhere else None,
                "standalone_samples": len(standalone),
                "attempts": len(state.alpha_ids),
                "tier": tier,
                "reason": (
                    "standalone signal is real and the canonical levers are exhausted, so a "
                    "new shape is the only remaining lever"
                    if tier == 0
                    else "standalone signal is real but the canonical levers are not exhausted"
                    if tier == 1
                    else "standalone signal is real"
                ),
            }
        )
    rows.sort(key=lambda row: (row["tier"], -row["best_sharpe"]))
    return rows


def unproven_fields(
    registry: dict[str, Any],
    ledger: FamilyLedger,
    series: dict[str, dict[str, float]],
    active: list[str],
    limit: float = SELF_CORRELATION_LIMIT,
) -> set[str]:
    """Fields with an independent alpha that nonetheless fails its checks."""
    by_id = {
        str(alpha.get("id")): alpha
        for alpha in registry.get("alphas", [])
        if isinstance(alpha, dict) and alpha.get("id")
    }
    result: set[str] = set()
    for field_id, state in ledger.fields.items():
        if state.status == KILLED or not state.alpha_ids:
            continue
        status, _detail = classify_field(state, by_id, series, active, limit)
        if status == "unproven":
            result.add(field_id)
    return result


def plan(
    registry: dict[str, Any],
    catalog: dict[str, Any],
    ledger: FamilyLedger,
    series: dict[str, dict[str, float]] | None = None,
    active: list[str] | None = None,
    max_probes: int = 10,
    min_coverage: float = 0.6,
    exclude_categories: set[str] | None = None,
    speed_boost: float = 1.0,
    use_ucb: bool = True,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The full next-step plan: closures, promotions, repairs, then fresh probes.

    Closures run first and are applied to a working copy of the ledger, so a
    field the pool already covers is never also proposed for repair or probe.
    Repairs rank above probes because a field already measured is cheaper to
    finish than a new field is to open.

    ``use_ucb`` re-orders the simulatable actions within each kind by the
    allocator's score. Turn it off to fall back to the rule-based priority.
    """
    working = FamilyLedger({key: value for key, value in ledger.fields.items()})
    actions: list[Action] = []

    if series and active:
        # A stored kill is a conclusion drawn by an earlier criterion. Re-derive
        # it every cycle rather than treating it as permanent: the pool grows,
        # and the criterion itself can change. Fields that are no longer dead
        # go back to probed so they can be reconsidered.
        by_id = {
            str(alpha.get("id")): alpha
            for alpha in registry.get("alphas", [])
            if isinstance(alpha, dict) and alpha.get("id")
        }
        for field_id, state in working.fields.items():
            if not state.alpha_ids or state.status == PROMOTED:
                continue
            status, _detail = classify_field(
                state, by_id, series, active, SELF_CORRELATION_LIMIT
            )
            if status in {"dead", "exhausted"}:
                if state.status != KILLED:
                    actions.append(
                        Action(
                            kind=KILL,
                            field_id=field_id,
                            reason=(
                                "every attempt is already occupied by the submitted pool, "
                                "so no independent direction is left"
                                if status == "dead"
                                else "every recent attempt landed inside the submitted pool"
                            ),
                            priority=0.0,
                            evidence={"attempts": len(state.alpha_ids), "status": status},
                        )
                    )
                working.kill(field_id, status)
            elif state.status == KILLED:
                state.status = "probed"
                state.reason = "no longer fully occupied under the current criterion"
                state.updated_at = _now()

    seen_alphas: set[str] = set()
    promotions: dict[str, list[Action]] = {}
    failing: list[tuple[str, str, str, feasibility.Observation, dict[str, Any]]] = []
    for alpha in registry.get("alphas", []):
        if not isinstance(alpha, dict):
            continue
        alpha_id = str(alpha.get("id") or "")
        expression = str(alpha.get("expression") or "")
        if not alpha_id or not expression or alpha_id in seen_alphas:
            continue
        if str(alpha.get("status") or "").upper() == "ACTIVE":
            continue
        fields = signal_fields(expression, catalog)
        if len(fields) != 1:
            continue
        field_id = fields[0]
        state = working.get(field_id)
        if state is not None and state.status == KILLED:
            continue
        observation = feasibility.Observation.from_alpha(alpha)
        seen_alphas.add(alpha_id)

        if not observation.failing:
            promotion = _promotion(field_id, alpha_id, expression, observation, series, active)
            if promotion.kind == PROMOTE:
                promotions.setdefault(field_id, []).append(promotion)
            else:
                actions.append(promotion)
            continue
        failing.append((field_id, alpha_id, expression, observation, alpha))

    # Siblings of one field are the same factor at 0.96-0.99 correlation, so
    # only the strongest is worth surfacing. The rest are recorded as evidence
    # rather than as separate submission candidates.
    for field_id, candidates in promotions.items():
        best = max(candidates, key=lambda action: action.evidence.get("sharpe") or 0.0)
        best.evidence["siblings"] = [
            {"alpha_id": action.alpha_id, "sharpe": action.evidence.get("sharpe")}
            for action in candidates
            if action.alpha_id != best.alpha_id
        ]
        working.promote(field_id, best.alpha_id, best.reason)
        actions.append(best)

    # Promoting marks the field as holding a candidate, not as finished: the
    # candidate is only spent once it is submitted, which the closure pass above
    # detects on the next cycle.

    # Repairs run after promotions so a field that already produced a submittable
    # alpha is not also queued for more simulations on its near-misses.
    for field_id, alpha_id, expression, observation, alpha in failing:
        state = working.get(field_id)
        if state is not None and state.status in {KILLED, PROMOTED}:
            # A promoted field already holds a submittable candidate, and its
            # variants correlate at 0.96-0.99, so more repairs on it cannot
            # yield a second independent alpha.
            continue
        settings = alpha.get("settings") or {}
        decay = int(_as_float(settings.get("decay")) or 8)
        candidate = Candidate.parse(expression, decay=decay)
        if candidate is None:
            continue
        actions.extend(plan_from_observation(field_id, alpha_id, candidate, observation, working))

    actions.extend(
        plan_probes(
            catalog,
            working,
            max_probes,
            min_coverage,
            exclude_categories,
            occupied_categories(registry, catalog),
            speed_boost,
        )
    )

    order = {PROMOTE: 0, REPAIR: 1, MEASURE: 2, PROBE: 3, KILL: 4}

    unique: list[Action] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for action in actions:
        key = (action.kind, action.field_id, action.candidate.label() if action.candidate else "")
        if key in seen_keys:
            continue
        seen_keys.add(key)
        unique.append(action)

    ucb_report: dict[str, Any] = {"used": False}
    if use_ucb:
        ucb_report = _apply_ucb(unique, registry, settings)

    unique.sort(key=lambda action: (order.get(action.kind, 9), -action.priority))

    return {
        "speed_boost": round(speed_boost, 3),
        "ucb": ucb_report,
        "search_space": search_space(catalog, working, min_coverage, exclude_categories),
        "n_actions": len(unique),
        "by_kind": {
            kind: sum(1 for action in unique if action.kind == kind)
            for kind in (PROMOTE, REPAIR, MEASURE, PROBE, KILL)
        },
        "actions": [action.to_dict() for action in unique],
        "limits": {
            "self_correlation": SELF_CORRELATION_LIMIT,
            "mutual_correlation": MUTUAL_CORRELATION_LIMIT,
        },
    }


def _apply_ucb(
    actions: list[Action],
    registry: dict[str, Any],
    settings: dict[str, Any] | None,
) -> dict[str, Any]:
    """Re-prioritise simulatable actions with the allocator's UCB score.

    The action-kind ordering is left alone: repairs before probes is a
    structural property of the search, not a preference the model should
    override. UCB only decides the order *within* a kind, which is where a
    learned preference is both safe and useful.
    """
    from alpha_agent.brain.allocator import rank_candidates

    simulatable = [action for action in actions if action.candidate is not None]
    if len(simulatable) < 2:
        return {"used": False, "reason": "fewer than two simulatable actions"}

    payloads = [
        {
            "id": action.field_id,
            "family": action.field_id,
            "expression": action.candidate.expression,
            "settings": action.candidate.settings(settings),
            "parent_ids": [],
        }
        for action in simulatable
    ]
    try:
        ranked = rank_candidates(payloads, registry, settings=settings or {})
    except Exception as error:  # noqa: BLE001 - the rule-based order still stands
        return {"used": False, "reason": f"{type(error).__name__}: {error}"}

    by_expression = {
        str(item.get("expression")): item.get("allocator") or {} for item in ranked
    }
    scored = 0
    for action in simulatable:
        allocator = by_expression.get(action.candidate.expression)
        if not allocator:
            continue
        action.priority = float(allocator.get("ucb_score", action.priority))
        action.evidence["ucb"] = {
            "ucb_score": round(float(allocator.get("ucb_score", 0.0)), 4),
            "predicted_sharpe": round(float(allocator.get("predicted_sharpe", 0.0)), 4),
            "predicted_marginal_sharpe": round(float(allocator.get("predicted_marginal_sharpe", 0.0)), 4),
            "predicted_max_abs_corr": round(float(allocator.get("predicted_max_abs_corr", 0.0)), 4),
            "uncertainty": round(float(allocator.get("uncertainty", 0.0)), 4),
            "rank": allocator.get("rank"),
        }
        scored += 1
    return {"used": True, "n_scored": scored, "n_candidates": len(simulatable)}


def _promotion(
    field_id: str,
    alpha_id: str,
    expression: str,
    observation: feasibility.Observation,
    series: dict[str, dict[str, float]] | None,
    active: list[str] | None,
) -> Action:
    """A clean alpha is only worth surfacing if it is also independent."""
    candidate = Candidate.parse(expression)
    evidence: dict[str, Any] = {
        "sharpe": observation.sharpe,
        "returns": observation.returns,
        "turnover": observation.turnover,
    }
    if series and active:
        verdict = correlate.gate(alpha_id, series, active)
        evidence["pool_gate"] = verdict
        if verdict.get("result") == "FAIL":
            return Action(
                kind=KILL,
                field_id=field_id,
                reason=f"passes every check but is already in the pool: {verdict['reason']}",
                alpha_id=alpha_id,
                candidate=candidate,
                evidence=evidence,
            )
    return Action(
        kind=PROMOTE,
        field_id=field_id,
        reason="clears every platform check and is independent of the submitted pool",
        candidate=candidate,
        alpha_id=alpha_id,
        priority=2.0,
        evidence=evidence,
    )


def actions_to_jobs(
    plan_result: dict[str, Any],
    registry: dict[str, Any],
    limit: int = 24,
) -> dict[str, Any]:
    """Turn a plan into a job file the browser session can simulate.

    The controller stops short of calling the platform itself: submissions go
    through the logged-in browser session, so the plan is emitted as data and
    the loop resumes when the results are imported.
    """
    from alpha_agent.brain.repair import default_settings
    from alpha_agent.brain.verifier import verify_expression

    buckets: dict[str, list[dict[str, Any]]] = {PROBE: [], MEASURE: [], REPAIR: []}
    for action in plan_result.get("actions", []):
        kind = action.get("kind")
        if kind in buckets:
            buckets[kind].append(action)

    # A probe field emits a sign pair, and a field that is only half-run says
    # nothing about the field. Keeping each field's variants adjacent means the
    # round robin below opens a field whole or not at all, so the number of
    # fields probed matches the slots the planner allocated.
    probe_by_field: dict[str, list[dict[str, Any]]] = {}
    for action in buckets[PROBE]:
        probe_by_field.setdefault(str(action.get("field_id") or ""), []).append(action)
    buckets[PROBE] = [action for group in probe_by_field.values() for action in group]

    jobs: list[dict[str, Any]] = []
    seen: set[str] = set()

    def emit(kind: str, action: dict[str, Any]) -> None:
        expression = action.get("expression") or ""
        if not expression or expression in seen:
            return
        seen.add(expression)
        candidate = Candidate.parse(expression)
        if candidate is None:
            return
        decay = action.get("decay")
        if decay is not None:
            candidate = replace(candidate, decay=int(decay))
        settings = candidate.settings(default_settings())
        report = verify_expression(expression, settings)
        if not report.get("passed"):
            return
        jobs.append(
            {
                "job_id": f"{kind}__{action.get('field_id')}__{candidate.label()}",
                "kind": kind,
                "expression": expression,
                "settings": settings,
                "changes": {},
                "verification": report,
                "family": str(action.get("field_id") or ""),
                "scan": {
                    "variant": "autonomy",
                    "action": kind,
                    "lever": action.get("lever") or "",
                    "from_alpha": action.get("alpha_id") or "",
                    "reason": action.get("reason") or "",
                    # Keep the allocator's reasoning with the job, so the order
                    # the batch ran in can be audited after the fact.
                    "ucb": (action.get("evidence") or {}).get("ucb"),
                },
            }
        )

    # Round-robin across kinds. Taking the plan in priority order let the
    # measurement queue consume the whole budget, so fresh probes never ran and
    # a shape experiment had no field baseline to compare against.
    order = [REPAIR, PROBE, MEASURE]
    index = 0
    while len(jobs) < limit and any(buckets[kind][index:] for kind in order):
        for kind in order:
            if index < len(buckets[kind]) and len(jobs) < limit:
                emit(kind, buckets[kind][index])
        index += 1
    return {"jobs": jobs}
