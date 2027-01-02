from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any


from alpha_agent.brain.agent import default_output_dir as default_brain_candidate_dir
from alpha_agent.brain.agent import propose_brain_candidates
from alpha_agent.brain.allocator import allocator_summary, rank_candidates
from alpha_agent.brain.dashboard import build_brain_dashboard
from alpha_agent.brain.evidence import ClaimEvidenceGraph
from alpha_agent.brain.feedback import feedback_summary, load_feedback, record_feedback
from alpha_agent.brain.failure_memory import build_failure_memory, memory_feedback, save_failure_memory
from alpha_agent.brain.iteration import build_iteration_candidates, write_iteration_plan
from alpha_agent.brain.literature import BrainLiteratureReviewAgent
from alpha_agent.brain.hashing import lookup as lookup_simulation_cache
from alpha_agent.brain.ledger import record_trial
from alpha_agent.brain.fields import load_catalog
from alpha_agent.brain.mutation import generate_mechanism_mutations, write_mutations
from alpha_agent.brain.pool import apply_pool_metrics
from alpha_agent.brain.robustness import build_brain_jobs, write_jobs
from alpha_agent.brain.scan import generate_hybrid_candidates, generate_scan_candidates, write_scan
from alpha_agent.brain.statistics import apply_statistics
from alpha_agent.brain.stress import apply_stress
from alpha_agent.brain.store import BRAIN_ROOT, REGISTRY_PATH, ingest_browser_export, load_registry
from alpha_agent.brain.success_memory import (
    build_success_memory,
    save_success_memory,
    success_feedback,
)
from alpha_agent.brain.autonomy import run_autonomy
from alpha_agent.brain.verifier import verify_candidates
from alpha_agent.agents.deepseek import DeepSeekClient, total_spent_rmb
from alpha_agent.config import PATHS


def _deepseek_client() -> DeepSeekClient:

    usage_log = PATHS.artifacts / "agent_runs" / "deepseek_usage.jsonl"
    return DeepSeekClient(log_path=usage_log, initial_spent_rmb=total_spent_rmb(usage_log))


def _load_brain_candidates(path: Path) -> list[dict[str, str]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    items = payload.get("candidates") if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        raise ValueError("candidate file must contain a candidates list")
    return [dict(item) for item in items if isinstance(item, dict)]


def _active_pool_feedback(registry: dict[str, Any]) -> str:
    active = [alpha for alpha in registry.get("alphas", []) if alpha.get("status") == "ACTIVE"]
    if not active:
        return "No active pool is available."
    lines = []
    for alpha in active[:12]:
        pool = alpha.get("pool") or {}
        lines.append(
            f"- {alpha.get('id')}: {alpha.get('expression', '')} | "
            f"Sharpe={float((alpha.get('metrics') or {}).get('sharpe') or 0):.2f} | "
            f"max_corr={float(pool.get('max_abs_corr') or 0):.2f}"
        )
    return "Active pool to diversify against:\n" + "\n".join(lines)


def _brain_propose(args: argparse.Namespace) -> None:
    client = _deepseek_client()
    registry = load_registry()
    feedback = args.feedback
    if not feedback:
        active = [alpha for alpha in registry.get("alphas", []) if alpha.get("status") == "ACTIVE"]
        if active:
            feedback = "Avoid or materially differentiate from these active expressions:\n" + "\n".join(
                f"- {alpha.get('expression', '')}" for alpha in active[:10]
            )
    feedback = (feedback or "No prior feedback.") + "\n" + _active_pool_feedback(registry)
    memory = build_failure_memory(registry)
    save_failure_memory(memory)
    feedback += "\n" + memory_feedback(memory)
    output_dir = Path(args.output) if args.output else default_brain_candidate_dir()
    candidates, summary = propose_brain_candidates(
        client,
        n_candidates=args.n,
        feedback=feedback,
        output_dir=output_dir,
    )
    registry = load_registry()
    verified = verify_candidates(candidates, registry=registry, catalog=load_catalog())
    valid = [candidate for candidate in verified if candidate["verification"]["passed"]]
    ranked = rank_candidates(valid, registry)
    (output_dir / "candidates_verified.json").write_text(
        json.dumps(ranked, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for candidate in verified:
        record_trial(
            str(candidate.get("expression") or ""),
            search_budget_id=output_dir.name,
            source="brain_propose",
            status="VERIFIED" if candidate["verification"]["passed"] else "VERIFIER_REJECTED",
            failure_codes=candidate["verification"].get("codes") or [],
            notes="candidate proposal",
        )
    summary["n_verified"] = len(valid)
    summary["n_verifier_rejected"] = len(verified) - len(valid)
    summary["output"] = str(output_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    for candidate in ranked:
        allocator = candidate.get("allocator") or {}
        print(
            f"- {candidate['family']}: {candidate['expression']} "
            f"UCB={allocator.get('ucb_score', 0):.3f}"
        )


def _brain_review_literature(args: argparse.Namespace) -> None:
    candidates = _load_brain_candidates(Path(args.candidates))
    if args.limit and args.limit > 0:
        candidates = candidates[: args.limit]
    client = _deepseek_client()
    output_dir = BRAIN_ROOT / "literature" / datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)
    agent = BrainLiteratureReviewAgent(
        client,
        output_dir=output_dir,
        cache_dir=BRAIN_ROOT / "literature_cache",
        min_score=args.min_score,
    )
    results = []
    for candidate in candidates:
        result = agent.review(candidate)
        results.append(result)
        record_trial(
            str(candidate.get("expression") or ""),
            search_budget_id=output_dir.name,
            source="literature_review",
            status="LITERATURE_ACCEPTED" if result.get("decision") == "accept" else "LITERATURE_REJECTED",
            failure_codes=[] if result.get("decision") == "accept" else ["LITERATURE_REJECTED"],
            notes=f"score={result.get('economic_score', 0):.3f}",
        )
        print(
            f"{candidate.get('family', 'factor')}: score={result.get('economic_score', 0):.3f} "
            f"decision={result.get('decision')} credible={result.get('credible_source_count', 0)}"
        )
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"n": len(results), "min_score": args.min_score, "output": str(summary_path)}, indent=2))


def _brain_review_claims(args: argparse.Namespace) -> None:
    candidates = _load_brain_candidates(Path(args.candidates))
    if args.limit and args.limit > 0:
        candidates = candidates[: args.limit]
    client = _deepseek_client()
    output_dir = BRAIN_ROOT / "claims" / datetime.now().strftime("%Y%m%d_%H%M%S")
    graph = ClaimEvidenceGraph(
        client,
        output_dir=output_dir,
        cache_dir=BRAIN_ROOT / "claim_cache",
    )
    results = []
    for candidate in candidates:
        result = graph.build(candidate)
        results.append(result)
        record_trial(
            str(candidate.get("expression") or ""),
            search_budget_id=output_dir.name,
            source="claim_review",
            status="CLAIM_GATE_PASS" if result.get("claim_gate_pass") else "CLAIM_GATE_FAIL",
            failure_codes=[] if result.get("claim_gate_pass") else ["LITERATURE_REJECTED"],
            notes=f"support={result.get('claim_support_mean', 0):.3f}",
        )
        print(
            f"{candidate.get('family', 'factor')}: support={result.get('claim_support_mean', 0):.3f} "
            f"contradiction={result.get('claim_contradiction_mean', 0):.3f} "
            f"gate={result.get('claim_gate_pass')} unresolved={result.get('unresolved_claims')}"
        )
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"n": len(results), "output": str(summary_path)}, indent=2))


def _brain_feedback(args: argparse.Namespace) -> None:
    if args.alpha_id and args.decision:
        record = record_feedback(
            args.alpha_id,
            args.decision,
            args.reason,
            tags=args.tags,
            expression=args.expression or "",
        )
        print(json.dumps(record, indent=2, ensure_ascii=False))
        return
    print(json.dumps({"summary": feedback_summary(), "records": load_feedback()}, indent=2, ensure_ascii=False))


def _brain_rank(args: argparse.Namespace) -> None:
    candidates = _load_brain_candidates(Path(args.candidates))
    settings = json.loads(args.settings) if args.settings else {}
    ranked = rank_candidates(candidates, load_registry(), settings=settings)
    output = Path(args.output) if args.output else BRAIN_ROOT / "ranked_candidates.json"
    output.write_text(json.dumps(ranked, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"n": len(ranked), "output": str(output), "allocator": allocator_summary(load_registry())}, indent=2))
    for item in ranked[: args.limit or len(ranked)]:
        allocator = item["allocator"]
        print(f"{allocator['rank']:>2} {item.get('family', 'factor')}: UCB={allocator['ucb_score']:.3f} pred={allocator['predicted_sharpe']:.3f}")


def _brain_statistics(args: argparse.Namespace) -> None:
    registry_path = Path(args.registry) if args.registry else REGISTRY_PATH
    registry = load_registry(registry_path)
    root = registry_path.parent
    statistics = apply_statistics(registry, pnl_root=root, ledger_path=root / "search_ledger.jsonl")
    stress = apply_stress(registry, pnl_root=root)
    pool = apply_pool_metrics(registry, pnl_root=root)
    from alpha_agent.brain.store import save_registry

    save_registry(registry.get("alphas", []), account=registry.get("account"), path=registry_path)
    print(json.dumps({"statistics": statistics, "stress": stress, "pool": pool}, indent=2, ensure_ascii=False))


def _brain_failure_memory(args: argparse.Namespace) -> None:
    registry = load_registry()
    memory = build_failure_memory(registry)
    path = save_failure_memory(memory)
    print(json.dumps({"path": str(path), "n_alphas": memory["n_alphas"], "failure_counts": memory["failure_counts"], "repair_actions": memory["repair_actions"]}, indent=2, ensure_ascii=False))


def _brain_success_memory(args: argparse.Namespace) -> None:
    registry = load_registry()
    memory = build_success_memory(registry)
    path = save_success_memory(memory)
    print(
        json.dumps(
            {
                "path": str(path),
                "n_alphas": memory["n_alphas"],
                "n_passing_all_checks": memory["n_passing_all_checks"],
                "n_active": memory["n_active"],
                "n_signatures": len(memory["signature_stats"]),
                "n_saturated": len(memory["saturated_signatures"]),
                "n_promising_unsaturated": sum(
                    1 for item in memory["promising_signatures"] if not item["saturated"]
                ),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if args.prompt:
        print(success_feedback(memory))


def _brain_autonomy(args: argparse.Namespace) -> None:
    client = _deepseek_client() if args.shapes else None
    result = run_autonomy(
        max_probes=args.max_probes,
        max_jobs=args.max_jobs,
        min_coverage=args.min_coverage,
        output=Path(args.output) if args.output else None,
        emit_jobs=args.jobs,
        propose_shapes=args.shapes,
        client=client,
        use_ucb=not args.no_ucb,
    )
    summary = {
        "ledger": result["ledger"],
        "speed_prior": result.get("speed_prior"),
        "ucb": result["plan"].get("ucb"),
        "search_space": result["plan"].get("search_space"),
        "n_actions": result["plan"]["n_actions"],
        "by_kind": result["plan"]["by_kind"],
    }
    if result.get("shapes"):
        summary["shapes"] = result["shapes"]
    if result.get("jobs_path"):
        summary["jobs"] = str(result["jobs_path"])
        summary["n_jobs"] = result["n_jobs"]
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.verbose:
        for action in result["plan"]["actions"][: args.limit or len(result["plan"]["actions"])]:
            print(
                f"  {action['kind']:8s} {action['field_id'][:34]:36s} "
                f"{action['label'][:26]:28s} {action['reason'][:60]}"
            )


def _brain_iterate(args: argparse.Namespace) -> None:
    client = _deepseek_client()
    registry = load_registry()
    candidates, memory = build_iteration_candidates(
        client,
        registry=registry,
        n_candidates=args.n,
        include_mutations=not args.no_mutations,
        max_mutations=args.max_mutations,
    )
    path = write_iteration_plan(candidates, memory, Path(args.output) if args.output else None)
    print(json.dumps({"n_candidates": len(candidates), "plan": str(path), "memory": str(BRAIN_ROOT / 'failure_memory.json')}, indent=2))
    for candidate in candidates[: args.limit or len(candidates)]:
        allocator = candidate.get("allocator") or {}
        print(f"{allocator.get('rank', 0):>2} {candidate.get('family', 'factor')}: {candidate.get('expression', '')}")


def _brain_scan(args: argparse.Namespace) -> None:
    catalog = load_catalog()
    candidates = (
        generate_hybrid_candidates(
            catalog,
            max_fields_per_tag=args.max_fields_per_tag,
            max_candidates=args.max_candidates,
        )
        if args.hybrid
        else generate_scan_candidates(
            catalog,
            max_fields_per_tag=args.max_fields_per_tag,
            max_candidates=args.max_candidates,
        )
    )
    registry = load_registry()
    verified = verify_candidates(candidates, settings={"universe": args.universe}, registry=registry, catalog=catalog)
    valid = [candidate for candidate in verified if candidate["verification"]["passed"]]
    ranked = rank_candidates(valid, registry, settings={"universe": args.universe})
    output = Path(args.output) if args.output else BRAIN_ROOT / "scans" / f"scan_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    write_scan(ranked[: args.top], output)
    print(json.dumps({"n_generated": len(candidates), "n_verified": len(valid), "n_output": min(args.top, len(ranked)), "output": str(output)}, indent=2))
    for candidate in ranked[: args.top]:
        allocator = candidate.get("allocator") or {}
        print(f"{allocator.get('rank', 0):>3} {candidate.get('family', 'factor')}: {candidate.get('expression', '')}")


def _brain_mutate(args: argparse.Namespace) -> None:
    catalog = load_catalog()
    candidates = generate_mechanism_mutations(
        max_candidates=args.max_candidates,
        catalog=catalog,
        relations=args.relations or None,
        transforms=args.transforms or None,
        families=args.families or None,
    )
    registry = load_registry()
    verified = verify_candidates(candidates, settings={"universe": args.universe}, registry=registry, catalog=catalog)
    ranked = rank_candidates(
        [candidate for candidate in verified if candidate["verification"]["passed"]],
        registry,
        settings={"universe": args.universe},
    )
    output = Path(args.output) if args.output else BRAIN_ROOT / "candidates" / f"mutations_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    write_mutations(ranked, output)
    families = sorted({(candidate.get("mutation") or {}).get("relation_family", "unknown") for candidate in ranked})
    print(
        json.dumps(
            {
                "n_generated": len(candidates),
                "n_verified": len(ranked),
                "n_relations": len({(candidate.get("mutation") or {}).get("relation") for candidate in ranked}),
                "families": families,
                "output": str(output),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    for candidate in ranked[: args.limit or len(ranked)]:
        allocator = candidate.get("allocator") or {}
        print(f"{allocator.get('rank', 0):>2} {candidate['family']}: {candidate['expression']}")



def _brain_prepare_robustness(args: argparse.Namespace) -> None:
    candidates = _load_brain_candidates(Path(args.candidates))
    base_settings = {
        "instrumentType": "EQUITY",
        "region": args.region,
        "universe": args.universe,
        "delay": args.delay,
        "decay": args.decay,
        "neutralization": args.neutralization,
        "truncation": args.truncation,
        "pasteurization": "ON",
        "unitHandling": "VERIFY",
        "nanHandling": "OFF",
        "language": "FASTEXPR",
        "visualization": False,
        "startDate": args.start,
        "endDate": args.end,
        "testPeriod": "P1Y",
        "simulationMode": "FULL",
    }
    oos_settings = None
    if args.oos_start and args.oos_end:
        oos_settings = {**base_settings, "startDate": args.oos_start, "endDate": args.oos_end}
    registry = load_registry()
    verified = verify_candidates(candidates, settings=base_settings, registry=registry, allow_existing=True, catalog=load_catalog())
    valid = [candidate for candidate in verified if candidate["verification"]["passed"]]
    if not valid:
        raise ValueError("no candidate passed the independent verifier")
    ranked = rank_candidates(valid, registry, settings=base_settings)
    if args.budget and args.budget > 0:
        ranked = ranked[: args.budget]
    all_jobs = []
    cached = 0
    for candidate in ranked:
        jobs = build_brain_jobs(
            candidate,
            base_settings,
            oos_settings=oos_settings,
            max_variants=args.max_variants,
        )
        for job in jobs:
            cached_entry = lookup_simulation_cache(
                str(job.get("expression") or ""),
                job.get("settings") or {},
                path=BRAIN_ROOT / "simulation_cache.json",
            )
            if cached_entry:
                job["cached_alpha_id"] = cached_entry.get("alpha_id")
                cached += 1
        all_jobs.extend(jobs)
    output = Path(args.jobs) if args.jobs else BRAIN_ROOT / f"jobs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    write_jobs(all_jobs, output)
    print(
        json.dumps(
            {
                "n_candidates": len(candidates),
                "n_verified": len(valid),
                "n_jobs": len(all_jobs),
                "n_cached": cached,
                "jobs": str(output),
            },
            indent=2,
        )
    )


def _brain_verify(args: argparse.Namespace) -> None:
    candidates = _load_brain_candidates(Path(args.candidates)) if args.candidates else [{"expression": args.expression}]
    settings = json.loads(args.settings) if args.settings else None
    results = verify_candidates(candidates, settings=settings, registry=load_registry(), catalog=load_catalog())
    print(json.dumps(results, indent=2, ensure_ascii=False))


def _brain_ledger(args: argparse.Namespace) -> None:
    from alpha_agent.brain.ledger import ledger_summary

    print(json.dumps(ledger_summary(), indent=2, ensure_ascii=False))


def _brain_import(args: argparse.Namespace) -> None:
    export_path = Path(args.export) if args.export else BRAIN_ROOT / "browser_export.json"
    registry_path = Path(args.registry) if args.registry else REGISTRY_PATH
    dashboard_path = Path(args.dashboard) if args.dashboard else BRAIN_ROOT / "dashboard.html"
    summary = ingest_browser_export(export_path, registry_path=registry_path, merge=not args.replace)
    output = build_brain_dashboard(registry_path=registry_path, output_path=dashboard_path)
    summary["dashboard"] = str(output)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def _build_brain_dashboard(args: argparse.Namespace) -> None:
    registry_path = Path(args.registry) if args.registry else REGISTRY_PATH
    dashboard_path = Path(args.dashboard) if args.dashboard else BRAIN_ROOT / "dashboard.html"
    output = build_brain_dashboard(registry_path=registry_path, output_path=dashboard_path)
    print(output)


def _serve_dashboard(args: argparse.Namespace) -> None:
    from alpha_agent.server import serve

    serve(
        host=args.host,
        port=args.port,
        brain_dashboard_path=Path(args.brain_dashboard) if args.brain_dashboard else None,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="BrainAlphaMiner")
    subparsers = parser.add_subparsers(dest="command", required=True)

    brain_scan = subparsers.add_parser("brain-scan")
    brain_scan.add_argument("--max-fields-per-tag", type=int, default=20)
    brain_scan.add_argument("--max-candidates", type=int, default=400)
    brain_scan.add_argument("--top", type=int, default=20)
    brain_scan.add_argument("--hybrid", action="store_true", help="Combine new fields with the validated OEY base")
    brain_scan.add_argument("--universe", default="TOP3000")
    brain_scan.add_argument("--output", default=None)
    brain_scan.set_defaults(func=_brain_scan)

    brain_memory = subparsers.add_parser("brain-failure-memory")
    brain_memory.set_defaults(func=_brain_failure_memory)

    brain_success = subparsers.add_parser("brain-success-memory")
    brain_success.add_argument("--prompt", action="store_true", help="Also print the prompt text")
    brain_success.set_defaults(func=_brain_success_memory)

    brain_autonomy = subparsers.add_parser("brain-autonomy")
    brain_autonomy.add_argument(
        "--max-probes",
        type=int,
        default=4,
        help=(
            "Fields to open with a probe. Each field emits a sign pair, and the job "
            "writer takes a third of --max-jobs for probes, so this should be "
            "--max-jobs // 6 for the slot allocation to match what actually runs"
        ),
    )
    brain_autonomy.add_argument("--max-jobs", type=int, default=24)
    brain_autonomy.add_argument("--min-coverage", type=float, default=0.6)
    brain_autonomy.add_argument("--jobs", action="store_true", help="Also write a simulation job file")
    brain_autonomy.add_argument(
        "--no-ucb",
        action="store_true",
        help="Fall back to the rule-based priority instead of the allocator's UCB ordering",
    )
    brain_autonomy.add_argument(
        "--shapes",
        type=int,
        default=0,
        help="Ask the model for this many new shape skeletons (fields are still chosen by the planner)",
    )
    brain_autonomy.add_argument("--output", default=None)
    brain_autonomy.add_argument("--verbose", action="store_true")
    brain_autonomy.add_argument("--limit", type=int, default=0)
    brain_autonomy.set_defaults(func=_brain_autonomy)

    brain_iterate = subparsers.add_parser("brain-iterate")
    brain_iterate.add_argument("--n", type=int, default=6)
    brain_iterate.add_argument("--max-mutations", type=int, default=8)
    brain_iterate.add_argument("--no-mutations", action="store_true")
    brain_iterate.add_argument("--output", default=None)
    brain_iterate.add_argument("--limit", type=int, default=0)
    brain_iterate.set_defaults(func=_brain_iterate)

    brain_mutate = subparsers.add_parser("brain-mutate")
    brain_mutate.add_argument("--max-candidates", type=int, default=24)
    brain_mutate.add_argument("--universe", default="TOP3000")
    brain_mutate.add_argument("--relations", nargs="*", default=None, help="Restrict to these relation names")
    brain_mutate.add_argument("--transforms", nargs="*", default=None, help="Restrict to these transform names")
    brain_mutate.add_argument("--families", nargs="*", default=None, help="Restrict to these relation families")
    brain_mutate.add_argument("--output", default=None)
    brain_mutate.add_argument("--limit", type=int, default=0)
    brain_mutate.set_defaults(func=_brain_mutate)

    brain_verify = subparsers.add_parser("brain-verify")
    brain_verify.add_argument("--expression", default=None)
    brain_verify.add_argument("--candidates", default=None)
    brain_verify.add_argument("--settings", default=None, help="JSON settings object")
    brain_verify.set_defaults(func=_brain_verify)

    brain_ledger = subparsers.add_parser("brain-ledger")
    brain_ledger.set_defaults(func=_brain_ledger)

    brain_import = subparsers.add_parser("brain-import")
    brain_import.add_argument("--export", default=None, help="Browser-session export JSON")
    brain_import.add_argument("--registry", default=None)
    brain_import.add_argument("--dashboard", default=None)
    brain_import.add_argument("--replace", action="store_true", help="Replace registry instead of merging")
    brain_import.set_defaults(func=_brain_import)

    brain_propose = subparsers.add_parser("brain-propose")
    brain_propose.add_argument("--n", type=int, default=5)
    brain_propose.add_argument("--feedback", default=None)
    brain_propose.add_argument("--output", default=None)
    brain_propose.set_defaults(func=_brain_propose)

    brain_literature = subparsers.add_parser("brain-review-literature")
    brain_literature.add_argument("--candidates", required=True)
    brain_literature.add_argument("--min-score", type=float, default=0.50)
    brain_literature.add_argument("--limit", type=int, default=0)
    brain_literature.set_defaults(func=_brain_review_literature)

    brain_claims = subparsers.add_parser("brain-review-claims")
    brain_claims.add_argument("--candidates", required=True)
    brain_claims.add_argument("--limit", type=int, default=0)
    brain_claims.set_defaults(func=_brain_review_claims)

    brain_feedback = subparsers.add_parser("brain-feedback")
    brain_feedback.add_argument("--alpha-id", default=None)
    brain_feedback.add_argument("--decision", choices=["approve", "reject", "hold"], default=None)
    brain_feedback.add_argument("--reason", default="")
    brain_feedback.add_argument("--expression", default="")
    brain_feedback.add_argument("--tags", nargs="*", default=[])
    brain_feedback.set_defaults(func=_brain_feedback)

    brain_rank = subparsers.add_parser("brain-rank")
    brain_rank.add_argument("--candidates", required=True)
    brain_rank.add_argument("--settings", default=None)
    brain_rank.add_argument("--output", default=None)
    brain_rank.add_argument("--limit", type=int, default=0)
    brain_rank.set_defaults(func=_brain_rank)

    brain_statistics = subparsers.add_parser("brain-statistics")
    brain_statistics.add_argument("--registry", default=None)
    brain_statistics.set_defaults(func=_brain_statistics)

    brain_jobs = subparsers.add_parser("brain-prepare-robustness")
    brain_jobs.add_argument("--candidates", required=True)
    brain_jobs.add_argument("--jobs", default=None)
    brain_jobs.add_argument("--region", default="USA")
    brain_jobs.add_argument("--universe", default="TOP1000")
    brain_jobs.add_argument("--delay", type=int, default=1)
    brain_jobs.add_argument("--decay", type=int, default=4)
    brain_jobs.add_argument("--neutralization", default="SUBINDUSTRY")
    brain_jobs.add_argument("--truncation", type=float, default=0.08)
    brain_jobs.add_argument("--start", default="2019-01-01")
    brain_jobs.add_argument("--end", default="2023-12-31")
    brain_jobs.add_argument("--oos-start", default=None)
    brain_jobs.add_argument("--oos-end", default=None)
    brain_jobs.add_argument("--max-variants", type=int, default=64)
    brain_jobs.add_argument("--budget", type=int, default=0, help="Maximum ranked candidates to enqueue")
    brain_jobs.set_defaults(func=_brain_prepare_robustness)

    brain_dashboard = subparsers.add_parser("build-brain-dashboard")
    brain_dashboard.add_argument("--registry", default=None)
    brain_dashboard.add_argument("--dashboard", default=None)
    brain_dashboard.set_defaults(func=_build_brain_dashboard)

    serve = subparsers.add_parser("serve-dashboard")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)

    serve.add_argument("--brain-dashboard", default=None)
    serve.set_defaults(func=_serve_dashboard)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
