"""Entry point for the unattended loop.

One cycle is: rebuild the family ledger from the registry, plan the next
actions, and optionally emit them as a simulation job file. Nothing here needs
judgement from a human or an agent, so the same inputs always produce the same
plan and a cycle can be resumed after a restart.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from alpha_agent.brain import planner
from alpha_agent.brain.correlate import series_from_registry, submitted_ids
from alpha_agent.brain.family_ledger import FAMILY_LEDGER_PATH, build_ledger_from_registry
from alpha_agent.brain.fields import load_catalog
from alpha_agent.brain.repair import Candidate
from alpha_agent.brain.store import BRAIN_ROOT, load_registry

AUTONOMY_PLAN_PATH = BRAIN_ROOT / "autonomy_plan.json"
AUTONOMY_JOBS_PATH = BRAIN_ROOT / "jobs_autonomy.json"


def _shape_label(expression: str, alpha: dict[str, Any]) -> str | None:
    settings = alpha.get("settings") or {}
    try:
        decay = int(float(settings.get("decay") or 8))
    except (TypeError, ValueError):
        decay = 8
    candidate = Candidate.parse(expression, decay=decay)
    return candidate.label() if candidate else None


def run_autonomy(
    max_probes: int = 4,
    max_jobs: int = 24,
    min_coverage: float = 0.6,
    output: Path | None = None,
    emit_jobs: bool = False,
    registry: dict[str, Any] | None = None,
    catalog: dict[str, Any] | None = None,
    ledger_path: Path | None = None,
    propose_shapes: int = 0,
    client: Any = None,
    use_ucb: bool = True,
) -> dict[str, Any]:
    """Run one planning cycle and persist both the plan and the ledger.

    ``ledger_path`` exists so a replay against a historical registry does not
    overwrite the conclusions the live loop depends on.

    ``propose_shapes`` asks the language model for new skeletons. Every accepted
    skeleton is paired with the same field, so a difference in the result is
    attributable to the shape rather than to the field.
    """
    registry = registry if registry is not None else load_registry()
    catalog = catalog if catalog is not None else load_catalog()

    ledger = build_ledger_from_registry(
        registry,
        catalog,
        lambda expression: planner.signal_fields(expression, catalog),
        _shape_label,
        path=ledger_path or FAMILY_LEDGER_PATH,
    )
    series = series_from_registry(registry)
    active = submitted_ids(registry)

    speed_boost, speed_detail = planner.learn_speed_boost(registry, catalog)
    plan_result = planner.plan(
        registry,
        catalog,
        ledger,
        series=series,
        active=active,
        max_probes=max_probes,
        min_coverage=min_coverage,
        speed_boost=speed_boost,
        use_ucb=use_ucb,
    )

    plan_path = output or AUTONOMY_PLAN_PATH
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(
        json.dumps(plan_result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    ledger.save(ledger_path or FAMILY_LEDGER_PATH)

    result: dict[str, Any] = {
        "ledger": ledger.summary(),
        "speed_prior": speed_detail,
        "plan": plan_result,
        "plan_path": str(plan_path),
    }

    shape_payload: dict[str, Any] = {"jobs": []}
    if propose_shapes and client is not None:
        shape_payload = _shape_jobs(
            client,
            registry,
            catalog,
            ledger,
            n_shapes=propose_shapes,
            min_coverage=min_coverage,
        )
        result["shapes"] = shape_payload["report"]

    if emit_jobs:
        payload = planner.actions_to_jobs(plan_result, registry, limit=max_jobs)
        payload["jobs"].extend(shape_payload["jobs"])
        jobs_path = AUTONOMY_JOBS_PATH
        jobs_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        result["jobs_path"] = jobs_path
        result["n_jobs"] = len(payload["jobs"])

    return result


def _shape_jobs(
    client: Any,
    registry: dict[str, Any],
    catalog: dict[str, Any],
    ledger: Any,
    n_shapes: int,
    min_coverage: float,
) -> dict[str, Any]:
    """Propose skeletons, validate them, and pair each with one shared field."""
    from alpha_agent.brain import shapes
    from alpha_agent.brain.success_memory import build_success_memory
    from alpha_agent.brain.verifier import verify_expression

    memory = build_success_memory(registry)
    history = shapes.load_shape_history()
    track_record = shapes.shape_track_record(registry, history)
    try:
        accepted, detail = shapes.propose_shapes(
            client,
            n_shapes=n_shapes,
            saturated_signatures=memory.get("saturated_signatures") or [],
            distilled_rules=memory.get("distilled_rules") or [],
            registry=registry,
            catalog=catalog,
            series=series_from_registry(registry),
            track_record=track_record,
        )
    except Exception as error:  # noqa: BLE001 - the mechanical plan still stands
        return {
            "jobs": [],
            "report": {"error": f"{type(error).__name__}: {error}", "n_accepted": 0},
        }

    # The canonical levers and a proposed skeleton are different levers, so a
    # field closed for one is still open for the other. The best target is a
    # field that has shown real signal and whose canonical levers are exhausted:
    # there is something to find, and the cheap levers already failed to escape
    # the pool. Untested fields are excluded because a shape cannot rescue a
    # field with no signal.
    series = series_from_registry(registry)
    active = submitted_ids(registry)
    ranked = planner.shape_candidate_fields(registry, ledger, series, active, catalog=catalog)
    if not ranked:
        return {
            "jobs": [],
            "report": {
                "n_accepted": len(accepted),
                "error": "no field with demonstrated signal left to pair the shapes with",
            },
        }
    chosen = ranked[0]
    signal = str(chosen["field_id"])
    signal_origin = f"{chosen['status']} tier {chosen['tier']}"
    signal_detail = chosen

    jobs: list[dict[str, Any]] = []
    # Control: the canonical shape on the same field. Without it a shape result
    # cannot be attributed, because a dead field would fail under every shape.
    control_expression = shapes.materialize(shapes.CANONICAL_SHAPE, signal)
    control_settings = Candidate(signal=signal).settings()
    control_report = verify_expression(control_expression, control_settings)
    if control_report.get("passed"):
        jobs.append(
            {
                "job_id": f"shape00_control__{signal}",
                "kind": "shape_control",
                "expression": control_expression,
                "settings": control_settings,
                "changes": {},
                "verification": control_report,
                "family": signal,
                "scan": {
                    "variant": "llm_shape_control",
                    "skeleton": shapes.CANONICAL_SHAPE,
                    "mechanism": "canonical shape on the same field, as the baseline",
                },
            }
        )

    for index, proposal in enumerate(accepted, start=1):
        expression = shapes.materialize(proposal.skeleton, signal)
        settings = Candidate.parse(expression)
        settings = settings.settings() if settings else Candidate(signal=signal).settings()
        report = verify_expression(expression, settings)
        if not report.get("passed"):
            continue
        jobs.append(
            {
                "job_id": f"shape{index:02d}__{signal}",
                "kind": "shape",
                "expression": expression,
                "settings": settings,
                "changes": {},
                "verification": report,
                "family": signal,
                "scan": {
                    "variant": "llm_shape",
                    "skeleton": proposal.skeleton,
                    "mechanism": proposal.mechanism,
                    "how_it_spreads": proposal.how_it_spreads,
                    "large_cap_behaviour": proposal.large_cap_behaviour,
                    "expected_speed": proposal.expected_speed,
                    "complexity": proposal.complexity,
                    "signature": proposal.signature,
                    # A proposal can pass a signature check only because the
                    # signature's measured independence is high; record both so
                    # the decision can be audited after the fact.
                    "signature_independence": proposal.signature_independence,
                    "relaxed": proposal.relaxed,
                },
            }
        )

    shapes.record_shape_jobs(jobs)

    return {
        "jobs": jobs,
        "report": {
            "signal": signal,
            "signal_origin": signal_origin,
            "signal_detail": signal_detail,
            "n_candidates_available": len(ranked),
            "n_tier0_available": sum(1 for row in ranked if row["tier"] == 0),
            "n_accepted": len(accepted),
            "n_jobs": len(jobs),
            "n_track_record": len(track_record),
            "accepted": [proposal.to_dict() for proposal in accepted],
            "rejected": detail["rejected"],
            "usage": detail["summary"].get("usage"),
        },
    }
