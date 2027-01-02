"""Shape proposals: the one job left to the language model.

Every family found so far came from a *shape*, not a field. Swapping
``returns`` for ``close/vwap`` for a customer-return sign left the factor
unchanged at 0.63-0.96 correlation, while changing the skeleton produced two
independent families. A parameter sweep cannot make that move, so this is where
the model is asked to contribute.

The model is deliberately not allowed to choose fields. It returns a skeleton
with a single ``{signal}`` placeholder; the planner picks the field, and the
skeleton is validated against the operator catalog and the saturated signatures
before anything is simulated.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from alpha_agent.brain import structure
from alpha_agent.brain.fields import load_catalog
from alpha_agent.brain.hashing import BRAIN_ROOT
from alpha_agent.brain.verifier import verify_expression

PLACEHOLDER = "{signal}"

# Every skeleton the model has proposed, with the expression it produced. The
# registry keeps no link between a skeleton and the alpha it became, and the
# jobs file is overwritten every cycle, so without this the model never sees
# what its own ideas scored.
SHAPE_HISTORY_PATH = BRAIN_ROOT / "shape_history.json"

# The shape the planner already explores exhaustively. A proposal that reduces
# to this is not new work.
CANONICAL_SHAPE = "group_neutralize(rank(-ts_rank({signal}, 250)), subindustry)"

SHAPE_SYSTEM_PROMPT = """
You propose alpha *shape skeletons* for WorldQuant BRAIN, not finished alphas.

A skeleton is a BRAIN Fast Expression template containing at least one
`{signal}` placeholder where the data field goes. The field is chosen later by
a deterministic planner, so never write a field name where `{signal}` belongs.
Any second field you need must be a fixed, real catalog field, because the
planner cannot pick a sensible pair.

## What counts as success

A shape is judged by whether the resulting alpha passes all eight platform
checks. Across <<N_ALPHAS>> simulated alphas the failures break down like this:

<<FAILURE_BULLETS>>

So the target is not "a high Sharpe" alone. It is a Sharpe that survives on
large caps, with enough turnover to earn returns, spread across many
instruments.

## What is blocking submission right now

<<BOTTLENECK>>

A proposal that does not address this is unlikely to be submittable however
good its other metrics are.

## Candidates that miss by a small margin

These pass every other check and miss one by a narrow gap. They are the
cheapest things to fix, and they show which direction is nearly enough. A shape
that fixes a near miss here is not the same shape that fixes the bottleneck
above, so say which one you are aiming at.

<<NEAR_MISSES>>

## What has actually worked

Of the <<N_SUBMITTED>> submitted alphas, <<TS_RANK_SHARE>> pass the signal
through `ts_rank` and most wrap
that in a cross-sectional `rank` before any combination. When two terms are
combined, the combination is a sum of separately ranked terms, not a product.
The recurring patterns are:

    group_neutralize(rank(-ts_rank({signal}, N)), subindustry)
    group_neutralize(rank(-ts_rank(if_else(is_nan({signal}), 0, {signal}), N)), subindustry)
    group_neutralize(rank(-ts_rank(ts_mean({signal}, M), N)), subindustry)
    rank(ts_rank(A, N)) + rank(ts_rank(B, N))

Measured over the whole registry, shapes containing a product or quotient
actually pass slightly more often (<<PRODUCT_RATE>> vs <<PLAIN_RATE>>), so
avoid them for their own sake is not the lesson. The lesson is that the outer
`rank` and the inner `ts_rank` are what spread the signal across the
cross-section, and removing them is what causes concentration and sub-universe
failures.

## Constraints, all enforced by a verifier after you answer

- Use only operators the account can call. These are NOT callable and fail
  immediately: regression_neut, vector_neut, ts_returns, ts_skewness,
  ts_kurtosis, ts_decay_exp_window, clamp, truncate, keep, tanh, fraction.
- `hump` takes exactly one positional argument and its threshold must be the
  `hump=` keyword.
- No Python syntax, no assignment, no future data.

## How complex a skeleton may be

Simple skeletons are not the whole answer, and complexity is not automatically
better either. <<OP_SPACE>> The measurable evidence does not punish complexity:
among single-statement alphas, six operators show a median out-of-sample Sharpe
of 1.33 against 0.26 for one to three, and four operators are independent of
the submitted pool 72.9% of the time against 55.1% for one to three.

So propose a range: up to 6 time-series operators and up to 4 fields besides
`{signal}`. Include both short skeletons and long ones in the same batch — a
batch of only simple shapes wastes the unexplored space, and a batch of only
elaborate ones loses the cheap wins.

Prefer complexity that earns its place. A second field should be there because
it removes something from the first, not because it adds a correlated signal:
combining two legs of the same family raises correlation with the pool rather
than lowering it.

## Measured dead ends, do not re-propose these

- Neutralisation grouping and lookback window do not decorrelate. Both were
  swept and stayed above 0.93 against the submitted pool.
- Adding a fourth leg can raise correlation rather than lower it.
- `hump` on a ranked signal is inert: every threshold from 0.01 to 0.5 gave
  identical results.

## One thing you cannot fix

A shape cannot rescue a weak field. In five controlled experiments the
canonical shape on the chosen field scored between 0.36 and 0.89 Sharpe, and
every alternative shape landed in the same range. Propose shapes that give a
mediocre field a genuine second chance, not shapes that assume a strong one.

Return JSON only.
"""

SHAPE_USER_PROMPT = """
Propose {n} shape skeletons.

The shape already explored exhaustively, do not propose it or a near-clone:
{canonical}

Saturated structural signatures, avoid these:
{saturated}

Distilled rules from completed sweeps:
{rules}

Everything already simulated, oldest first. This is the complete record, not a
selection. Read it before you answer: a skeleton that has already been tried and
failed is not a new idea, and the fields that keep producing passing alphas are
the ones worth reshaping.
{history}

Your own past proposals and how they actually scored:
{track_record}

These are skeletons you already proposed, already simulated on the field named.
One that scored badly there will score badly again. One that scored well but
failed a named check needs that check fixed, not the same shape repeated.

For each skeleton return:
- skeleton: the template, containing at least one `{{signal}}`
- mechanism: what the shape isolates, in one sentence
- how_it_spreads: why the weights will not concentrate on a few instruments
- large_cap_behaviour: why the signal survives on the largest-cap subset
- expected_speed: "fast", "medium" or "slow", with the reason
- complexity: "simple" for up to 4 operators, "complex" for more

Do not propose a skeleton merely because it is different. A shape earns its
simulation by having a reason to spread across the cross-section and to
survive on large caps.

Return:
{{"shapes": [{{"skeleton": "...", "mechanism": "...", "how_it_spreads": "...",
"large_cap_behaviour": "...", "expected_speed": "...", "complexity": "..."}}]}}
"""


@dataclass
class ShapeProposal:
    skeleton: str
    mechanism: str = ""
    why_new: str = ""
    how_it_spreads: str = ""
    large_cap_behaviour: str = ""
    expected_speed: str = ""
    complexity: str = ""
    rejected: str = ""
    signature: str = ""
    signature_independence: float | None = None
    relaxed: str = ""
    operators: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "skeleton": self.skeleton,
            "mechanism": self.mechanism,
            "why_new": self.why_new,
            "how_it_spreads": self.how_it_spreads,
            "large_cap_behaviour": self.large_cap_behaviour,
            "expected_speed": self.expected_speed,
            "complexity": self.complexity,
            "rejected": self.rejected,
            "signature": self.signature,
            "signature_independence": self.signature_independence,
            "relaxed": self.relaxed,
            "operators": self.operators,
        }


def _extract_json(content: str) -> dict[str, Any]:
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")
        if start < 0 or end <= start:
            raise
        payload = json.loads(content[start : end + 1])
    if not isinstance(payload, dict):
        raise ValueError("model response must be a JSON object")
    return payload


def _probe_field(catalog: dict[str, Any]) -> str | None:
    """A high-coverage field used only to check a skeleton is well formed."""
    best: tuple[float, str] | None = None
    for entry in catalog.get("fields", []):
        if not isinstance(entry, dict) or not entry.get("usable_matrix"):
            continue
        try:
            coverage = float(entry.get("coverage") or 0.0)
        except (TypeError, ValueError):
            continue
        if coverage < 0.95:
            continue
        name = str(entry["id"])
        if best is None or coverage > best[0]:
            best = (coverage, name)
    return best[1] if best else None


def shape_signature(analysis: dict[str, Any]) -> str:
    """Structural signature without the field tags.

    Tags depend on which field fills the placeholder, so a skeleton is compared
    on the part of the signature that is actually a property of the shape.
    """
    groupings = ",".join(analysis.get("known_groupings") or []) or "none"
    transforms = ",".join(analysis.get("transform_classes") or []) or "none"
    return (
        f"group={groupings}"
        f"|nanfill={int(bool(analysis.get('nan_fill')))}"
        f"|multi={int(bool(analysis.get('multi_statement')))}"
        f"|xf={transforms}"
    )


def _submitted_signatures(registry: dict[str, Any], catalog: dict[str, Any]) -> set[str]:
    signatures: set[str] = set()
    for alpha in registry.get("alphas", []):
        if not isinstance(alpha, dict):
            continue
        if str(alpha.get("status") or "").upper() != "ACTIVE":
            continue
        expression = str(alpha.get("expression") or "")
        if not expression:
            continue
        signatures.add(shape_signature(structure.analyze_structure(expression, catalog)))
    return signatures


# Proposing a shape means reasoning about why its weights will spread and why it
# survives on large caps, so the model thinks before answering. Temperature is
# kept moderate: at 0.8 the same prompt produced between two and six accepted
# skeletons across runs, which makes a result hard to reproduce.
SHAPE_TEMPERATURE = 0.5
# The model lists low, high and max, so high was never the ceiling.
SHAPE_REASONING_EFFORT = "max"
# No ceiling of our own. Reasoning tokens count toward max_tokens, so any limit
# we set is a limit on how long the model may think before it has to answer, and
# a call that reaches it truncates the JSON mid-string. The client sends the
# model's own maximum instead.
SHAPE_MAX_TOKENS = None

# A structural signature is only a proxy for "will this correlate with the
# pool". Measured on the registry it is a poor one for single-statement shapes:
# the busiest saturated signature has a median within-group correlation of 0.24
# and 94% of its pairs are independent, while multi-statement signatures sit at
# 0.98 with under 15% independent. Rejecting a proposal on signature alone
# therefore blocks a large region that is demonstrably diverse.
SIGNATURE_SAMPLE = 25
DIVERSE_SIGNATURE_THRESHOLD = 0.5

_SIGNATURE_CACHE: dict[tuple[int, str], dict[str, float]] = {}


def signature_independence(
    registry: dict[str, Any],
    series: dict[str, dict[str, float]],
    catalog: dict[str, Any],
    sample: int = SIGNATURE_SAMPLE,
) -> dict[str, float]:
    """Fraction of within-signature pairs that are independent of each other.

    Sampled rather than exhaustive: the busiest signature holds hundreds of
    alphas, and an exhaustive pairwise pass would be millions of correlations.
    """
    import itertools
    import random

    from alpha_agent.brain.correlate import pearson

    key = (len(registry.get("alphas", [])), str(sample))
    cached = _SIGNATURE_CACHE.get(key)
    if cached is not None:
        return cached

    groups: dict[str, list[str]] = {}
    for alpha in registry.get("alphas", []):
        if not isinstance(alpha, dict):
            continue
        expression = str(alpha.get("expression") or "")
        alpha_id = str(alpha.get("id") or "")
        if not expression or alpha_id not in series:
            continue
        signature = shape_signature(structure.analyze_structure(expression, catalog))
        groups.setdefault(signature, []).append(alpha_id)

    random.seed(0)
    result: dict[str, float] = {}
    for signature, ids in groups.items():
        if len(ids) < 4:
            continue
        chosen = ids if len(ids) <= sample else random.sample(ids, sample)
        correlations = [
            abs(value)
            for left, right in itertools.combinations(chosen, 2)
            for value in [pearson(series[left], series[right])]
            if value is not None
        ]
        if not correlations:
            continue
        result[signature] = sum(1 for c in correlations if c <= 0.70) / len(correlations)

    _SIGNATURE_CACHE[key] = result
    return result


def validate_shape(
    skeleton: str,
    catalog: dict[str, Any],
    saturated: set[str],
    submitted: set[str],
    independence: dict[str, float] | None = None,
) -> ShapeProposal:
    """Check a skeleton before it is allowed to cost a simulation."""
    proposal = ShapeProposal(skeleton=skeleton)
    count = skeleton.count(PLACEHOLDER)
    if count < 1:
        proposal.rejected = f"contains no {PLACEHOLDER}, so the planner cannot place a field"
        return proposal
    # More than one occurrence is fine and common: a conditional shape has to
    # reference the signal on both sides of the test. Every occurrence is
    # filled with the same field, so there is no ambiguity.
    other = re.findall(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}", skeleton)
    unknown = sorted({name for name in other if name != "signal"})
    if unknown:
        proposal.rejected = f"unknown placeholder(s): {', '.join(unknown)}"
        return proposal
    if skeleton.strip() == CANONICAL_SHAPE:
        proposal.rejected = "identical to the canonical shape the planner already sweeps"
        return proposal

    probe = _probe_field(catalog)
    if probe is None:
        proposal.rejected = "no high-coverage field available to validate against"
        return proposal
    expression = skeleton.replace(PLACEHOLDER, probe)
    report = verify_expression(expression)
    if not report.get("passed"):
        proposal.rejected = "; ".join(report.get("errors", []))[:240] or "verifier rejected it"
        return proposal

    analysis = structure.analyze_structure(expression, catalog)
    proposal.signature = shape_signature(analysis)
    proposal.operators = sorted(analysis.get("operators") or [])
    # A signature is only a proxy for "this will correlate with the pool", and a
    # weak one: the busiest signature occupied by a submitted alpha has 80% of
    # its within-signature pairs independent. Where the measured independence is
    # high, sharing a signature is not evidence of correlation, so the proposal
    # is allowed through and the rate is recorded for audit.
    rate = (independence or {}).get(proposal.signature)
    diverse = rate is not None and rate > DIVERSE_SIGNATURE_THRESHOLD
    if proposal.signature in submitted:
        if not diverse:
            proposal.rejected = f"signature {proposal.signature} is already in the submitted pool"
            return proposal
        proposal.signature_independence = round(rate, 4)
        proposal.relaxed = "submitted"
    elif proposal.signature in saturated:
        if not diverse:
            proposal.rejected = f"signature {proposal.signature} is already saturated"
            return proposal
        proposal.signature_independence = round(rate, 4)
        proposal.relaxed = "saturated"
    return proposal


FAILURE_EXPLANATIONS = {
    "LOW_SUB_UNIVERSE_SHARPE": (
        "The check compares the alpha's Sharpe on the largest-cap subset against a limit "
        "derived from its overall Sharpe. A shape whose signal lives only in small caps "
        "fails here even with a high headline Sharpe."
    ),
    "LOW_FITNESS": (
        "Fitness is `sharpe * sqrt(abs(returns) / max(turnover, 0.125))`, so a shape that "
        "trades slowly earns few returns and caps out regardless of Sharpe."
    ),
    "LOW_SHARPE": "The headline Sharpe is under the 1.25 limit.",
    "CONCENTRATED_WEIGHT": "Weights pile onto a handful of instruments.",
    "HIGH_TURNOVER": "Turnover is above the limit, which also drags fitness down.",
    "LOW_TURNOVER": "Turnover is under the floor, so the alpha cannot earn returns.",
    "SELF_CORRELATION": "It correlates above 0.70 with an alpha already submitted.",
    "IS_OOS_DIVERGENCE": "In-sample and out-of-sample Sharpe diverge too far.",
    "OOS_WEAK": "Out-of-sample Sharpe is too weak.",
    "DUPLICATE_FAMILY": "The expression duplicates one already in the registry.",
}


def _registry_metric(alpha: dict[str, Any], key: str) -> float | None:
    try:
        value = float((alpha.get("metrics") or {}).get(key))
    except (TypeError, ValueError):
        return None
    return None if value != value else value


def _failed_checks(alpha: dict[str, Any]) -> list[str]:
    return [
        str(check.get("name"))
        for check in (alpha.get("checks") or [])
        if str(check.get("result", "")).upper() == "FAIL" and check.get("name")
    ]


def load_shape_history(path: Path = SHAPE_HISTORY_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    records = payload.get("proposals") if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        return []
    return [item for item in records if isinstance(item, dict)]


def record_shape_jobs(jobs: list[dict[str, Any]], path: Path = SHAPE_HISTORY_PATH) -> int:
    """Append proposed skeletons to the durable history, keyed by expression."""
    history = load_shape_history(path)
    known = {str(item.get("expression") or "").strip() for item in history}
    added = 0
    for job in jobs:
        if str(job.get("kind") or "") not in {"shape", "shape_control"}:
            continue
        expression = str(job.get("expression") or "").strip()
        if not expression or expression in known:
            continue
        scan = job.get("scan") or {}
        history.append(
            {
                "expression": expression,
                "field": str(job.get("family") or ""),
                "skeleton": str(scan.get("skeleton") or ""),
                "mechanism": str(scan.get("mechanism") or ""),
                "signature": str(scan.get("signature") or ""),
                "complexity": str(scan.get("complexity") or ""),
                "control": str(job.get("kind")) == "shape_control",
            }
        )
        known.add(expression)
        added += 1
    if added:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps({"proposals": history}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        tmp.replace(path)
    return added


def shape_track_record(
    registry: dict[str, Any],
    history: list[dict[str, Any]],
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Join proposed skeletons to their measured outcomes.

    The join is on the expression, which is deterministic once the field fills
    the placeholder, so the registry needs no extra bookkeeping.
    """
    by_expression = {
        str(alpha.get("expression") or "").strip(): alpha
        for alpha in registry.get("alphas", [])
        if isinstance(alpha, dict) and str(alpha.get("expression") or "").strip()
    }
    rows: list[dict[str, Any]] = []
    for item in history:
        alpha = by_expression.get(str(item.get("expression") or "").strip())
        if alpha is None:
            continue
        rows.append(
            {
                "skeleton": str(item.get("skeleton") or ""),
                "field": str(item.get("field") or ""),
                "control": bool(item.get("control")),
                "sharpe": _registry_metric(alpha, "sharpe"),
                "fitness": _registry_metric(alpha, "fitness"),
                "failures": _failed_checks(alpha),
                "passed": bool(alpha.get("checks_pass_all")),
            }
        )
    rows.sort(key=lambda row: row["sharpe"] if row["sharpe"] is not None else -99.0, reverse=True)
    return rows[:limit] if limit else rows


def _format_metric(value: float | None, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


def _check_entry(alpha: dict[str, Any], name: str) -> dict[str, Any] | None:
    for check in alpha.get("checks") or []:
        if str(check.get("name")) == name:
            return check
    return None


def _check_value_text(alpha: dict[str, Any], name: str, label: str) -> str:
    """A check's measured value against its limit, or nothing when unmeasured."""
    check = _check_entry(alpha, name)
    if not check or check.get("value") is None:
        return ""
    try:
        value = float(check["value"])
    except (TypeError, ValueError):
        return ""
    try:
        limit = float(check["limit"])
    except (KeyError, TypeError, ValueError):
        return f"{label} {value:.4f}"
    return f"{label} {value:.4f}/{limit:.2f}"


def render_history(registry: dict[str, Any]) -> str:
    """Every alpha that produced a result, oldest first.

    The context window is a million tokens and the whole record is about a tenth
    of that, so nothing has to be summarised away or dropped.
    """
    rows = [
        alpha
        for alpha in registry.get("alphas", [])
        if isinstance(alpha, dict) and str(alpha.get("expression") or "").strip()
    ]
    rows.sort(key=lambda alpha: str(alpha.get("date_created") or ""))
    lines: list[str] = []
    for alpha in rows:
        expression = " ".join(str(alpha["expression"]).split())
        marker = " [SUBMITTED]" if str(alpha.get("status") or "").upper() == "ACTIVE" else ""
        sharpe = _registry_metric(alpha, "sharpe")
        if sharpe is None:
            outcome = "no result"
        else:
            verdict = (
                "PASS"
                if alpha.get("checks_pass_all")
                else "FAIL " + (",".join(_failed_checks(alpha)) or "unrecorded")
            )
            # The measured self-correlation is what tells a near miss from a dead
            # end, and without it the pool is invisible: the submitted alphas
            # would read as ordinary passing rows.
            self_corr = _check_value_text(alpha, "SELF_CORRELATION", "selfcorr")
            outcome = (
                f"sharpe {_format_metric(sharpe, '.2f')} "
                f"fitness {_format_metric(_registry_metric(alpha, 'fitness'), '.2f')} "
                f"turnover {_format_metric(_registry_metric(alpha, 'turnover'), '.3f')}"
                + (f" | {self_corr}" if self_corr else "")
                + f" | {verdict}"
            )
        lines.append(f"{alpha.get('id')}{marker} | {expression} | {outcome}")
    return "\n".join(lines) or "- nothing has been simulated yet"


def _pending_checks(alpha: dict[str, Any]) -> list[str]:
    return [
        str(check.get("name"))
        for check in (alpha.get("checks") or [])
        if str(check.get("result", "")).upper() == "PENDING" and check.get("name")
    ]


def _check_gap(alpha: dict[str, Any], name: str) -> float:
    """Distance from a check's limit, so the closest attempts sort first."""
    check = _check_entry(alpha, name)
    if not check:
        return float("inf")
    try:
        return abs(float(check["value"]) - float(check["limit"]))
    except (KeyError, TypeError, ValueError):
        return float("inf")


def bottleneck_report(registry: dict[str, Any], examples: int = 5) -> dict[str, Any]:
    """Which check blocks candidates that have reached the last gate.

    A candidate only counts once every one of its checks has been evaluated. The
    platform leaves a check pending when an earlier one already failed, so an
    alpha with a pending check never arrived at the final gate and cannot say
    which gate stopped it. Counting those anyway would name the wrong gate: every
    alpha that fails an early check looks like it was blocked only by that check.

    Among fully evaluated alphas the bottleneck is the check that is the sole
    failure. Nothing here names a check, so the answer moves by itself when the
    pool or the platform changes.
    """
    single: Counter[str] = Counter()
    blocked: dict[str, list[dict[str, Any]]] = {}
    n_evaluated = 0
    n_unresolved = 0
    for alpha in registry.get("alphas", []):
        if not isinstance(alpha, dict) or not str(alpha.get("expression") or "").strip():
            continue
        if _pending_checks(alpha):
            n_unresolved += 1
            continue
        n_evaluated += 1
        failures = _failed_checks(alpha)
        if len(failures) != 1:
            continue
        name = failures[0]
        single[name] += 1
        blocked.setdefault(name, []).append(
            {
                "id": str(alpha.get("id") or ""),
                "expression": " ".join(str(alpha["expression"]).split()),
                "sharpe": _registry_metric(alpha, "sharpe"),
                "fitness": _registry_metric(alpha, "fitness"),
                "value_text": _check_value_text(alpha, name, name.lower()),
                "gap": _check_gap(alpha, name),
            }
        )
    for rows in blocked.values():
        rows.sort(key=lambda row: (row["gap"], -(row["sharpe"] or 0.0)))

    pool = [
        {
            "id": str(alpha.get("id") or ""),
            "expression": " ".join(str(alpha["expression"]).split()),
            "sharpe": _registry_metric(alpha, "sharpe"),
            "fitness": _registry_metric(alpha, "fitness"),
        }
        for alpha in registry.get("alphas", [])
        if isinstance(alpha, dict)
        and str(alpha.get("status") or "").upper() == "ACTIVE"
        and str(alpha.get("expression") or "").strip()
    ]
    pool.sort(key=lambda row: row["sharpe"] if row["sharpe"] is not None else -99.0, reverse=True)

    check = single.most_common(1)[0][0] if single else ""
    return {
        "check": check,
        "n_blocked": single.get(check, 0),
        "single_failure_counts": dict(single.most_common()),
        "blocked": blocked.get(check, [])[:examples],
        "pool": pool,
        "n_evaluated": n_evaluated,
        "n_unresolved": n_unresolved,
    }


def render_bottleneck(report: dict[str, Any]) -> str:
    pool = report.get("pool") or []
    pool_lines = [
        f"- {row['expression']} | sharpe {_format_metric(row['sharpe'], '.2f')} "
        f"fitness {_format_metric(row['fitness'], '.2f')}"
        for row in pool
    ]
    pool_text = "\n".join(pool_lines) or "- nothing has been submitted yet"

    evaluated = report.get("n_evaluated", 0)
    unresolved = report.get("n_unresolved", 0)
    scope = (
        f"Of {evaluated} fully evaluated alphas, {report.get('n_blocked', 0)} pass every other "
        f"check and fail only this one. Another {unresolved} alphas still have a check the "
        f"platform never evaluated, because it stops at the first failure, so they never "
        f"reached this gate."
    )

    check = report.get("check") or ""
    if not check:
        return (
            f"No candidate has reached the last gate: of {evaluated} fully evaluated alphas, "
            f"none passes every check but one.\n\n"
            f"The submitted pool:\n{pool_text}"
        )

    explanation = FAILURE_EXPLANATIONS.get(check, "")
    blocked = report.get("blocked") or []
    blocked_lines = [
        f"- {row['id']} | {row['expression']} | sharpe {_format_metric(row['sharpe'], '.2f')} "
        f"fitness {_format_metric(row['fitness'], '.2f')}"
        + (f" | {row['value_text']}" if row["value_text"] else "")
        for row in blocked
    ]
    counts = report.get("single_failure_counts") or {}
    others = ", ".join(f"{name} {count}" for name, count in counts.items() if name != check)
    return (
        f"The check that blocks otherwise-complete candidates is {check}. {scope} "
        f"{explanation}\n\n"
        f"The submitted pool:\n{pool_text}\n\n"
        f"The closest attempts, nearest to the limit first:\n"
        + ("\n".join(blocked_lines) or "- none recorded")
        + (f"\n\nOther checks that block a fully evaluated candidate on their own: {others}." if others else "")
    )


def render_track_record(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "- none of your proposals has been simulated yet"
    lines: list[str] = []
    for row in rows:
        sharpe = "n/a" if row["sharpe"] is None else f"{row['sharpe']:.2f}"
        fitness = "n/a" if row["fitness"] is None else f"{row['fitness']:.2f}"
        verdict = (
            "passed every check"
            if row["passed"]
            else "failed " + (", ".join(row["failures"][:4]) or "an unrecorded check")
        )
        control = " [canonical control]" if row["control"] else ""
        lines.append(
            f"- {row['skeleton']} on {row['field']}{control}: "
            f"Sharpe {sharpe}, fitness {fitness}, {verdict}"
        )
    return "\n".join(lines)


def near_miss_report(
    registry: dict[str, Any],
    exclude_check: str = "",
    examples: int = 12,
    tolerance: float = 0.15,
) -> list[dict[str, Any]]:
    """Candidates that pass every check but one, and miss that one narrowly.

    The bottleneck section answers "what stops a finished candidate". This
    answers "what is nearly finished", which is a different question: a
    candidate short of fitness by a tenth is a different problem from one that
    correlates with the pool, and a shape that fixes the first is not the shape
    that fixes the second.
    """
    rows: list[dict[str, Any]] = []
    for alpha in registry.get("alphas", []):
        if not isinstance(alpha, dict) or not str(alpha.get("expression") or "").strip():
            continue
        failures = _failed_checks(alpha)
        if len(failures) != 1 or failures[0] == exclude_check:
            continue
        name = failures[0]
        check = _check_entry(alpha, name)
        if not check:
            continue
        try:
            value = float(check["value"])
            limit = float(check["limit"])
        except (KeyError, TypeError, ValueError):
            continue
        gap = abs(value - limit) / abs(limit) if limit else abs(value - limit)
        if gap > tolerance:
            continue
        rows.append(
            {
                "id": str(alpha.get("id") or ""),
                "expression": " ".join(str(alpha["expression"]).split()),
                "sharpe": _registry_metric(alpha, "sharpe"),
                "fitness": _registry_metric(alpha, "fitness"),
                "check": name,
                "value": value,
                "limit": limit,
                "gap": gap,
                "unmeasured": bool(_pending_checks(alpha)),
            }
        )
    rows.sort(key=lambda row: row["gap"])
    return rows[:examples]


def render_near_misses(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "- no candidate misses a single check by a narrow margin"
    lines = [
        f"- {row['id']} | {row['expression']} | sharpe {_format_metric(row['sharpe'], '.2f')} "
        f"fitness {_format_metric(row['fitness'], '.2f')} | {row['check']} "
        f"{row['value']:.4f} against a {row['limit']:.4f} limit ({row['gap'] * 100:.0f}% short)"
        + (" | its self-correlation was never evaluated" if row["unmeasured"] else "")
        for row in rows
    ]
    return "\n".join(lines)


def prompt_facts(registry: dict[str, Any], catalog: dict[str, Any]) -> dict[str, str]:
    """Registry facts the prompt states, computed rather than remembered.

    Each of these was a hardcoded string, and one had drifted far enough to
    mislead: the prompt claimed the six-to-eight operator band held twelve
    alphas when it held hundreds.
    """
    entries = [
        (alpha, structure.analyze_structure(str(alpha["expression"]), catalog))
        for alpha in registry.get("alphas", [])
        if isinstance(alpha, dict) and str(alpha.get("expression") or "").strip()
    ]
    n = len(entries)

    failures: Counter[str] = Counter()
    for alpha, _ in entries:
        failures.update(set(_failed_checks(alpha)))
    bullets = []
    for name, count in failures.most_common(3):
        share = 100.0 * count / n if n else 0.0
        explanation = FAILURE_EXPLANATIONS.get(name, "")
        bullets.append(f"- {name} — {share:.0f}% of alphas. {explanation}".rstrip())

    submitted = [
        (alpha, analysis)
        for alpha, analysis in entries
        if str(alpha.get("status") or "").upper() == "ACTIVE"
    ]
    ts_rank = sum(1 for _, analysis in submitted if "ts_rank" in (analysis.get("operators") or []))

    def _pass_rate(predicate) -> str:
        subset = [alpha for alpha, _ in entries if predicate(str(alpha["expression"]))]
        if not subset:
            return "n/a"
        passing = sum(1 for alpha in subset if alpha.get("checks_pass_all"))
        return f"{100.0 * passing / len(subset):.1f}%"

    op_counts = Counter(len(analysis.get("operators") or []) for _, analysis in entries)
    mode_ops, mode_n = op_counts.most_common(1)[0] if op_counts else (0, 0)
    max_ops = max(op_counts) if op_counts else 0

    report = bottleneck_report(registry)
    return {
        "N_ALPHAS": str(n),
        "FAILURE_BULLETS": "\n".join(bullets) or "- no failures recorded yet",
        "BOTTLENECK": render_bottleneck(report),
        "NEAR_MISSES": render_near_misses(
            near_miss_report(registry, exclude_check=str(report.get("check") or ""))
        ),
        "N_SUBMITTED": str(len(submitted)),
        "TS_RANK_SHARE": f"{100.0 * ts_rank / len(submitted):.0f}%" if submitted else "none",
        "PRODUCT_RATE": _pass_rate(lambda expression: "*" in expression or "/" in expression),
        "PLAIN_RATE": _pass_rate(
            lambda expression: "*" not in expression and "/" not in expression
        ),
        "OP_SPACE": (
            f"Across {n} simulated alphas the most-used skeleton size is {mode_ops} distinct "
            f"operators ({mode_n} alphas), and nothing above {max_ops} has ever been tried."
        ),
    }


def build_system_prompt(facts: dict[str, str]) -> str:
    prompt = SHAPE_SYSTEM_PROMPT
    for token, value in facts.items():
        prompt = prompt.replace(f"<<{token}>>", value)
    return prompt


def propose_shapes(
    client: Any,
    n_shapes: int = 6,
    saturated_signatures: list[str] | None = None,
    distilled_rules: list[dict[str, Any]] | None = None,
    registry: dict[str, Any] | None = None,
    catalog: dict[str, Any] | None = None,
    series: dict[str, dict[str, float]] | None = None,
    track_record: list[dict[str, Any]] | None = None,
) -> tuple[list[ShapeProposal], dict[str, Any]]:
    """Ask the model for skeletons, then keep only the ones that survive validation."""
    catalog = catalog or load_catalog()
    registry = registry or {}
    saturated = {shape_signature_of(item) for item in (saturated_signatures or [])}
    submitted = _submitted_signatures(registry, catalog)
    independence: dict[str, float] = {}
    if series:
        independence = signature_independence(registry, series, catalog)
    rules = "\n".join(
        f"- {rule.get('statement', '').strip()}" for rule in (distilled_rules or [])
    ) or "- none recorded yet"

    user_prompt = SHAPE_USER_PROMPT.format(
        n=n_shapes,
        canonical=CANONICAL_SHAPE,
        saturated="\n".join(sorted(saturated)) or "- none",
        rules=rules,
        history=render_history(registry),
        track_record=render_track_record(track_record or []),
    )
    # Reasoning tokens count toward max_tokens, so any ceiling we set is a ceiling
    # on how long the model may think before it must answer. None is passed here
    # and the client sends the model's own maximum.
    content, usage = client.chat(
        [
            {"role": "system", "content": build_system_prompt(prompt_facts(registry, catalog))},
            {"role": "user", "content": user_prompt},
        ],
        temperature=SHAPE_TEMPERATURE,
        max_tokens=SHAPE_MAX_TOKENS,
        json_mode=True,
        thinking=True,
        reasoning_effort=SHAPE_REASONING_EFFORT,
    )
    payload = _extract_json(content)
    raw = payload.get("shapes")
    if not isinstance(raw, list):
        raise ValueError("model response must contain a shapes list")

    accepted: list[ShapeProposal] = []
    rejected: list[ShapeProposal] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        skeleton = str(item.get("skeleton") or "").strip()
        if not skeleton or skeleton in seen:
            continue
        seen.add(skeleton)
        proposal = validate_shape(skeleton, catalog, saturated, submitted, independence)
        proposal.mechanism = str(item.get("mechanism") or "").strip()
        proposal.why_new = str(item.get("why_new") or "").strip()
        proposal.how_it_spreads = str(item.get("how_it_spreads") or "").strip()
        proposal.large_cap_behaviour = str(item.get("large_cap_behaviour") or "").strip()
        proposal.expected_speed = str(item.get("expected_speed") or "").strip()
        proposal.complexity = str(item.get("complexity") or "").strip()
        (rejected if proposal.rejected else accepted).append(proposal)

    summary = {
        "n_requested": n_shapes,
        "n_returned": len(raw),
        "n_accepted": len(accepted),
        "n_rejected": len(rejected),
        "n_diverse_signatures": sum(
            1 for rate in independence.values() if rate > DIVERSE_SIGNATURE_THRESHOLD
        ),
        "usage": usage.__dict__ if hasattr(usage, "__dict__") else str(usage),
    }
    return accepted, {"summary": summary, "rejected": [item.to_dict() for item in rejected]}


def shape_signature_of(signature: str) -> str:
    """Strip the field-tag segment from a success-memory signature.

    Success memory records ``group=..|nanfill=..|multi=..|xf=..|tags=..``; the
    tag segment depends on the field, so it cannot take part in comparing a
    skeleton whose field is not chosen yet.
    """
    parts = [segment for segment in str(signature).split("|") if not segment.startswith("tags=")]
    return "|".join(parts)


def materialize(skeleton: str, signal: str) -> str:
    return skeleton.replace(PLACEHOLDER, signal)
