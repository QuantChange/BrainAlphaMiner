from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from alpha_agent.adoption import run_adoption_review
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
from alpha_agent.agents.deepseek import DeepSeekClient
from alpha_agent.agents.evolution import FactorEvolutionSearch
from alpha_agent.agents.factor_agent import run_factor_agent
from alpha_agent.agents.literature import LiteratureReviewAgent
from alpha_agent.agents.timing_agent import run_timing_agent
from alpha_agent.backtest.baseline import equal_weight_baseline
from alpha_agent.backtest.multifactor import multifactor_portfolio_backtest
from alpha_agent.backtest.portfolio import (
    always_long_factor_backtest,
    equal_weight_universe_backtest,
    unified_portfolio_backtest,
)
from alpha_agent.config import PATHS, SP500_HISTORY_URL
from alpha_agent.dashboard import generate_dashboard
from alpha_agent.data.fred import (
    DEFAULT_SERIES,
    build_macro_panel,
    download_fred_series,
    download_fred_vintage,
    fred_api_key_from_env,
)
from alpha_agent.data.loader import load_research_data
from alpha_agent.data.market_state import build_market_state
from alpha_agent.data.prices import build_price_panel, download_prices
from alpha_agent.data.quality import (
    macro_coverage_report,
    price_coverage_report,
    sec_coverage_report,
    write_data_manifest,
)
from alpha_agent.data.sec import build_pit_fundamentals, download_sec_companies
from alpha_agent.data.sectors import build_sector_history, build_sector_map, sector_map_as_of
from alpha_agent.data.universe import build_universe, download_sp500_history
from alpha_agent.factors.alpha191 import alpha191_manifest


def _deepseek_client() -> DeepSeekClient:
    from alpha_agent.scheduler import total_spent_rmb

    usage_log = PATHS.artifacts / "agent_runs" / "deepseek_usage.jsonl"
    return DeepSeekClient(log_path=usage_log, initial_spent_rmb=total_spent_rmb(usage_log))


def _build_universe(args: argparse.Namespace) -> None:
    PATHS.ensure()
    history_path = PATHS.raw / "sp500_history.csv"
    if args.refresh or not history_path.exists():
        download_sp500_history(history_path, SP500_HISTORY_URL)
    report = build_universe(history_path, PATHS.processed)
    print(json.dumps(report, indent=2, ensure_ascii=False))


def _download_prices(args: argparse.Namespace) -> None:
    intervals = pd.read_parquet(PATHS.processed / "universe_intervals.parquet")
    if args.tickers:
        tickers = args.tickers
    else:
        tickers = sorted(intervals["ticker"].unique().tolist())
    if args.limit:
        tickers = tickers[: args.limit]

    summary = download_prices(tickers, args.start, args.end, PATHS.raw / "prices", args.pause)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary.to_csv(PATHS.artifacts / f"price_download_summary_{timestamp}.csv", index=False)
    summary.to_csv(PATHS.artifacts / "price_download_summary.csv", index=False)
    print(json.dumps(summary["status"].value_counts().to_dict(), indent=2))


def _download_sec(args: argparse.Namespace) -> None:
    intervals = pd.read_parquet(PATHS.processed / "universe_intervals.parquet")
    if args.current_only:
        tickers = sorted(intervals.loc[intervals["valid_to"].isna(), "ticker"].unique().tolist())
    else:
        tickers = args.tickers or sorted(intervals["ticker"].unique().tolist())
    if args.limit:
        tickers = tickers[: args.limit]
    summary = download_sec_companies(tickers, PATHS.raw / "sec", args.pause)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary.to_csv(PATHS.artifacts / f"sec_download_summary_{timestamp}.csv", index=False)
    summary.to_csv(PATHS.artifacts / "sec_download_summary.csv", index=False)
    print(json.dumps(summary["status"].value_counts().to_dict(), indent=2))


def _build_sec_facts(args: argparse.Namespace) -> None:
    facts = build_pit_fundamentals(
        PATHS.raw / "sec",
        PATHS.processed / "pit_fundamentals.parquet",
        core_only=not args.all_concepts,
    )
    print(json.dumps({"rows": len(facts), "tickers": int(facts["ticker"].nunique())}, indent=2))


def _review_adoption(args: argparse.Namespace) -> None:
    data = load_research_data(PATHS.processed, require_macro=True)
    run_dir = Path(args.run_dir) if args.run_dir else sorted((PATHS.artifacts / "agent_runs").glob("evolution_*"))[-1]
    evaluation = pd.read_csv(run_dir / "evolution_evaluation.csv")
    accepted = evaluation[evaluation["status"] == "accepted"].sort_values("score", ascending=False).head(args.max_candidates)

    def _clean(value: object) -> str:
        if pd.isna(value):
            return ""
        text = str(value)
        return "" if text.lower() == "nan" else text

    candidates = [
        {
            "family": _clean(row.get("family", "")),
            "expression": str(row["expression"]),
            "hypothesis": _clean(row.get("hypothesis", "")),
            "rationale": _clean(row.get("rationale", "")),
        }
        for _, row in accepted.iterrows()
    ]
    client = _deepseek_client()
    output_dir = PATHS.artifacts / "agent_runs" / ("adoption_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    literature_agent = LiteratureReviewAgent(
        client,
        output_dir=output_dir,
        cache_dir=PATHS.artifacts / "agent_runs" / "literature_cache",
    )
    review, summary = run_adoption_review(
        data,
        candidates,
        literature_agent,
        output_dir,
        min_literature_score=args.min_literature_score,
        oos_start=args.oos_start,
        oos_end=args.oos_end,
        max_variants=args.max_variants,
        screen_quant=not args.no_quant_screen,
        min_ic_tstat=args.min_ic_tstat,
        max_alpha191_corr=args.max_alpha191_corr,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(review[["family", "literature_score", "robustness_passed", "adoption_status", "rejection_reason"]].to_string(index=False))

    adopted = review[review["adoption_status"] == "adopted"]
    if not adopted.empty:
        top_factors = [
            {
                "family": row["family"],
                "expression": row["expression"],
                "valid_ic": row.get("base_valid_ic", 0.0),
                "valid_top50_excess_sharpe": row.get("base_valid_top50_sharpe", 0.0),
                "oos_ic": row.get("base_oos_ic", 0.0),
                "oos_top50_excess_sharpe": row.get("base_oos_top50_sharpe", 0.0),
                "literature_score": row.get("literature_score", 0.0),
            }
            for _, row in adopted.iterrows()
        ]
        adopted_summary = {
            "source_adoption_run": output_dir.name,
            "top_factors": top_factors,
        }
        (PATHS.artifacts / "agent_runs" / "best_factor_summary_adopted.json").write_text(
            json.dumps(adopted_summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (PATHS.artifacts / "agent_runs" / "best_factor_summary.json").write_text(
            json.dumps(adopted_summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def _review_provisional(args: argparse.Namespace) -> None:
    data = load_research_data(PATHS.processed, require_macro=True)
    summary_path = PATHS.artifacts / "agent_runs" / "best_factor_summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    candidates = [
        {
            "family": item.get("family", ""),
            "expression": str(item["expression"]),
            "hypothesis": item.get("hypothesis", ""),
            "rationale": item.get("rationale", ""),
        }
        for item in payload.get("top_factors", [])
        if item.get("expression")
    ]
    if not candidates:
        raise RuntimeError("best_factor_summary.json has no top_factors to review")
    client = _deepseek_client()
    output_dir = PATHS.artifacts / "agent_runs" / ("adoption_provisional_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    literature_agent = LiteratureReviewAgent(
        client,
        output_dir=output_dir,
        cache_dir=PATHS.artifacts / "agent_runs" / "literature_cache",
    )
    review, summary = run_adoption_review(
        data,
        candidates,
        literature_agent,
        output_dir,
        min_literature_score=args.min_literature_score,
        max_variants=args.max_variants,
        screen_quant=not args.no_quant_screen,
        min_ic_tstat=args.min_ic_tstat,
        max_alpha191_corr=args.max_alpha191_corr,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(review[["family", "literature_score", "quant_gate_passed", "robustness_passed", "adoption_status", "rejection_reason"]].to_string(index=False))
    adopted = review[review["adoption_status"] == "adopted"]
    if adopted.empty:
        payload["status"] = "literature_rejected"
        payload["literature_gate"] = {
            "min_literature_score": args.min_literature_score,
            "n_adopted": 0,
        }
        payload["literature_review"] = review[
            ["family", "literature_score", "adoption_status", "rejection_reason"]
        ].to_dict("records")
        payload["note"] = (
            "No factor passed literature + robustness. The provisional pool is kept for research only "
            "and must not be treated as an adopted strategy."
        )
        summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        pool_path = PATHS.artifacts / "agent_runs" / "multifactor_pool.json"
        if pool_path.exists():
            pool = json.loads(pool_path.read_text(encoding="utf-8"))
            pool["status"] = "literature_rejected"
            pool["note"] = "Research-only pool; the factors did not pass the literature gate."
            pool_path.write_text(json.dumps(pool, indent=2, ensure_ascii=False), encoding="utf-8")
        print("No factor passed literature + robustness; marked the provisional pool as literature_rejected.")
        return
    backup_summary = PATHS.artifacts / "agent_runs" / "best_factor_summary_pre_literature.json"
    backup_pool = PATHS.artifacts / "agent_runs" / "multifactor_pool_pre_literature.json"
    backup_summary.write_text(summary_path.read_text(encoding="utf-8"), encoding="utf-8")
    pool_path = PATHS.artifacts / "agent_runs" / "multifactor_pool.json"
    if pool_path.exists():
        backup_pool.write_text(pool_path.read_text(encoding="utf-8"), encoding="utf-8")
    top_factors = []
    for _, row in adopted.iterrows():
        top_factors.append(
            {
                "family": row["family"],
                "expression": row["expression"],
                "hypothesis": row.get("hypothesis", ""),
                "rationale": next(item["rationale"] for item in candidates if item["expression"] == row["expression"]),
                "literature_score": row.get("literature_score", 0.0),
                "valid_ic": row.get("valid_ic", 0.0),
                "valid_rank_ic": row.get("valid_rank_ic", 0.0),
                "valid_icir": row.get("valid_icir", 0.0),
                "valid_ic_tstat": row.get("valid_ic_tstat", 0.0),
                "valid_quintile_monotonic": row.get("valid_quintile_monotonic", False),
                "alpha191_max_corr": row.get("alpha191_max_corr", 0.0),
                "alpha191_top_name": row.get("alpha191_top_name", ""),
                "valid_top50_excess_sharpe": row.get("valid_top50_excess_sharpe", 0.0),
                "oos_ic": row.get("base_oos_ic", 0.0),
                "oos_top50_excess_sharpe": row.get("base_oos_top50_sharpe", 0.0),
                "adoption_status": "adopted",
            }
        )
    updated = {
        "source": output_dir.name,
        "status": "adopted_after_literature_and_robustness",
        "validation": summary.get("validation"),
        "oos": summary.get("oos"),
        "top_factors": top_factors,
    }
    summary_path.write_text(json.dumps(updated, indent=2, ensure_ascii=False), encoding="utf-8")
    (PATHS.artifacts / "agent_runs" / "best_factor_summary_adopted.json").write_text(
        json.dumps(updated, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    pool_path.write_text(
        json.dumps(
            {
                "status": "adopted",
                "factors": [{"name": item["family"], "expression": item["expression"]} for item in top_factors],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("Updated best_factor_summary.json and multifactor_pool.json with adopted factors.")
    print("Next: rerun run-multifactor-backtest and build-dashboard to refresh portfolio metrics.")


def _run_evolution(args: argparse.Namespace) -> None:
    data = load_research_data(PATHS.processed, require_macro=True)
    sector_path = PATHS.processed / "security_sector.parquet"
    sector_map = pd.read_parquet(sector_path) if args.neutralize and sector_path.exists() else None
    if args.neutralize:
        history_path = PATHS.processed / "security_sector_history.parquet"
        if history_path.exists():
            sector_map = sector_map_as_of(pd.read_parquet(history_path), args.valid_end)
    client = _deepseek_client()
    factor_summary = json.loads((PATHS.artifacts / "agent_runs" / "best_factor_summary.json").read_text(encoding="utf-8"))
    seeds = factor_summary["top_factors"][: args.seed_count]
    if args.seed_expression:
        seeds = [
            {
                "hypothesis": "User supplied seed",
                "expression": args.seed_expression,
                "family": "seed",
                "rationale": "User supplied seed",
            }
        ]
    search = FactorEvolutionSearch(
        client,
        data,
        PATHS.artifacts / "agent_runs" / ("evolution_" + datetime.now().strftime("%Y%m%d_%H%M%S")),
        neutralize=args.neutralize,
        sector_map=sector_map,
        screen_alpha191=not args.no_alpha191,
        min_ic_tstat=args.min_ic_tstat,
        max_alpha191_corr=args.max_alpha191_corr,
    )
    summary = search.run(seeds, iterations=args.iterations, candidates_per_expansion=args.candidates_per_expansion)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def _build_sector_map(args: argparse.Namespace) -> None:
    sectors = build_sector_map(PATHS.raw / "sec", PATHS.processed / "security_sector.parquet")
    history = build_sector_history(PATHS.raw / "sec", PATHS.processed / "security_sector_history.parquet")
    print(
        json.dumps(
            {
                "rows": len(sectors),
                "history_rows": len(history),
                "sectors": sectors["sector"].value_counts().to_dict(),
                "pit_status": history["pit_status"].value_counts().to_dict(),
            },
            indent=2,
        )
    )


def _build_price_panel(args: argparse.Namespace) -> None:
    panel = build_price_panel(PATHS.raw / "prices", PATHS.processed / "price_panel.parquet")
    print(json.dumps({"rows": len(panel), "tickers": int(panel["ticker"].nunique())}, indent=2))


def _download_fred(args: argparse.Namespace) -> None:
    api_key = fred_api_key_from_env()
    if not api_key and not args.allow_no_key_current:
        raise RuntimeError("Set FRED_API_KEY, or pass --allow-no-key-current for non-vintage current data")
    summary = download_fred_series(
        args.series,
        args.start,
        args.end,
        PATHS.raw / "fred",
        api_key=api_key,
        pause_seconds=args.pause,
    )
    summary.to_csv(PATHS.artifacts / "fred_download_summary.csv", index=False)
    print(json.dumps(summary["status"].value_counts().to_dict(), indent=2))
    if not api_key:
        print("Downloaded current observations only; vintage data requires a free FRED_API_KEY.")


def _download_fred_vintage(args: argparse.Namespace) -> None:
    api_key = fred_api_key_from_env()
    if not api_key:
        raise RuntimeError("Set FRED_API_KEY before downloading vintage data")
    for series_id in args.series:
        frame = download_fred_vintage(series_id, args.as_of, PATHS.raw / "fred", api_key)
        print(json.dumps({"series_id": series_id, "as_of": args.as_of, "rows": len(frame)}))


def _build_macro_panel(args: argparse.Namespace) -> None:
    panel = build_macro_panel(PATHS.raw / "fred", PATHS.processed / "macro_panel.parquet")
    print(json.dumps({"rows": len(panel), "series": int(panel.shape[1])}, indent=2))


def _coverage_report(args: argparse.Namespace) -> None:
    intervals = pd.read_parquet(PATHS.processed / "universe_intervals.parquet")
    panel = pd.read_parquet(PATHS.processed / "price_panel.parquet")
    report = price_coverage_report(intervals, panel, PATHS.artifacts)
    print(json.dumps(report, indent=2, ensure_ascii=False))


def _data_report(args: argparse.Namespace) -> None:
    reports: dict[str, object] = {}
    price_report_path = PATHS.artifacts / "price_coverage.json"
    if price_report_path.exists():
        reports["price"] = json.loads(price_report_path.read_text(encoding="utf-8"))
    facts_path = PATHS.processed / "pit_fundamentals.parquet"
    if facts_path.exists():
        reports["sec"] = sec_coverage_report(pd.read_parquet(facts_path), PATHS.artifacts)
    macro_path = PATHS.processed / "macro_panel.parquet"
    if macro_path.exists():
        reports["macro"] = macro_coverage_report(pd.read_parquet(macro_path), PATHS.artifacts)
    reports["files"] = write_data_manifest(PATHS.processed, PATHS.artifacts / "data_manifest.json")
    print(json.dumps(reports, indent=2, ensure_ascii=False))


def _build_market_state(args: argparse.Namespace) -> None:
    data = load_research_data(PATHS.processed, require_macro=True)
    factor_expression = args.factor_expression
    if not factor_expression:
        summary_path = PATHS.artifacts / "agent_runs" / "best_factor_summary.json"
        factor_expression = json.loads(summary_path.read_text(encoding="utf-8"))["top_factors"][0]["expression"]
    state, factor_return = build_market_state(data, factor_expression, PATHS.processed / "market_state.parquet")
    print(json.dumps({"rows": len(state), "columns": int(state.shape[1]), "factor_expression": factor_expression}, indent=2))


def _run_timing_agent(args: argparse.Namespace) -> None:
    state = pd.read_parquet(PATHS.processed / "market_state.parquet")
    client = _deepseek_client()
    output_dir = PATHS.artifacts / "agent_runs" / ("timing_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    evaluation, summary = run_timing_agent(
        client,
        state,
        output_dir,
        n_candidates=args.n_candidates,
        train_end=args.train_end,
        valid_start=args.valid_start,
        valid_end=args.valid_end,
        feedback=args.feedback,
        cost_bps=args.cost_bps,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(evaluation[["expression", "status", "valid_corr_5d", "strategy_sharpe", "reason"]].to_string(index=False))


def _run_multifactor_backtest(args: argparse.Namespace) -> None:
    data = load_research_data(PATHS.processed, require_macro=True)
    state = pd.read_parquet(PATHS.processed / "market_state.parquet")
    pool = json.loads((PATHS.artifacts / "agent_runs" / "multifactor_pool.json").read_text(encoding="utf-8"))
    timing_summary = json.loads((PATHS.artifacts / "agent_runs" / "timing_best_summary.json").read_text(encoding="utf-8"))
    timing_expressions = [] if args.no_timing else [item["expression"] for item in timing_summary["top_factors"][: args.timing_signals]]
    sector_path = PATHS.processed / "security_sector.parquet"
    sector_map = pd.read_parquet(sector_path) if args.neutralize and sector_path.exists() else None
    if args.neutralize:
        history_path = PATHS.processed / "security_sector_history.parquet"
        if history_path.exists():
            sector_map = sector_map_as_of(pd.read_parquet(history_path), args.end)
    result, metrics, weights = multifactor_portfolio_backtest(
        data,
        state,
        pool["factors"],
        timing_expressions,
        args.start,
        args.end,
        top_k=args.top_k,
        cost_bps=args.cost_bps,
        rebalance_frequency=args.rebalance,
        buffer_multiplier=args.buffer_multiplier,
        min_exposure=args.min_exposure,
        holding_bonus=args.holding_bonus,
        neutralize=args.neutralize,
        sector_map=sector_map,
        ic_window=args.ic_window,
        max_weight=args.max_factor_weight,
    )
    suffix = "_untimed" if args.no_timing else ""
    result.to_csv(PATHS.artifacts / f"multifactor{suffix}_portfolio.csv")
    weights.to_csv(PATHS.artifacts / f"multifactor{suffix}_weights.csv")
    summary = {"metrics": metrics, "factors": pool["factors"], "timing_expressions": timing_expressions}
    (PATHS.artifacts / f"multifactor{suffix}_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def _run_unified_backtest(args: argparse.Namespace) -> None:
    data = load_research_data(PATHS.processed, require_macro=True)
    state = pd.read_parquet(PATHS.processed / "market_state.parquet")
    factor_summary = json.loads((PATHS.artifacts / "agent_runs" / "best_factor_summary.json").read_text(encoding="utf-8"))
    timing_summary = json.loads((PATHS.artifacts / "agent_runs" / "timing_best_summary.json").read_text(encoding="utf-8"))
    factor_expression = args.factor_expression or factor_summary["top_factors"][0]["expression"]
    timing_expressions = [item["expression"] for item in timing_summary["top_factors"][: args.timing_signals]]
    sector_path = PATHS.processed / "security_sector.parquet"
    sector_map = pd.read_parquet(sector_path) if args.neutralize and sector_path.exists() else None
    if args.neutralize:
        history_path = PATHS.processed / "security_sector_history.parquet"
        if history_path.exists():
            sector_map = sector_map_as_of(pd.read_parquet(history_path), args.end)
    unified, unified_metrics = unified_portfolio_backtest(
        data,
        state,
        factor_expression,
        timing_expressions,
        args.start,
        args.end,
        top_k=args.top_k,
        cost_bps=args.cost_bps,
        rebalance_frequency=args.rebalance,
        buffer_multiplier=args.buffer_multiplier,
        min_exposure=args.min_exposure,
        neutralize=args.neutralize,
        sector_map=sector_map,
        holding_bonus=args.holding_bonus,
    )
    always_long, always_long_metrics = always_long_factor_backtest(
        data,
        factor_expression,
        args.start,
        args.end,
        top_k=args.top_k,
        cost_bps=args.cost_bps,
        rebalance_frequency=args.rebalance,
        buffer_multiplier=args.buffer_multiplier,
        neutralize=args.neutralize,
        sector_map=sector_map,
        holding_bonus=args.holding_bonus,
    )
    benchmark, benchmark_metrics = equal_weight_universe_backtest(
        data,
        args.start,
        args.end,
        cost_bps=args.cost_bps,
        rebalance_frequency=args.rebalance,
    )
    unified.to_csv(PATHS.artifacts / "unified_portfolio.csv")
    always_long.to_csv(PATHS.artifacts / "always_long_portfolio.csv")
    benchmark.to_csv(PATHS.artifacts / "benchmark_portfolio.csv")
    metrics = {
        "unified": unified_metrics,
        "always_long": always_long_metrics,
        "benchmark": benchmark_metrics,
        "factor_expression": factor_expression,
        "timing_expressions": timing_expressions,
    }
    (PATHS.artifacts / "unified_portfolio_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


def _build_dashboard(args: argparse.Namespace) -> None:
    unified = pd.read_csv(PATHS.artifacts / "unified_portfolio.csv", parse_dates=["date"]).set_index("date")
    always_long = pd.read_csv(PATHS.artifacts / "always_long_portfolio.csv", parse_dates=["date"]).set_index("date")
    benchmark = pd.read_csv(PATHS.artifacts / "benchmark_portfolio.csv", parse_dates=["date"]).set_index("date")
    metrics = json.loads((PATHS.artifacts / "unified_portfolio_metrics.json").read_text(encoding="utf-8"))
    state = pd.read_parquet(PATHS.processed / "market_state.parquet")
    data_summary = json.loads((PATHS.artifacts / "data_stage1_summary.json").read_text(encoding="utf-8"))
    timing_summary = json.loads((PATHS.artifacts / "agent_runs" / "timing_best_summary.json").read_text(encoding="utf-8"))
    multifactor_path = PATHS.artifacts / "multifactor_portfolio.csv"
    multifactor_result = pd.read_csv(multifactor_path, parse_dates=["date"]).set_index("date") if multifactor_path.exists() else None
    multifactor_metrics_path = PATHS.artifacts / "multifactor_metrics.json"
    multifactor_payload = (
        json.loads(multifactor_metrics_path.read_text(encoding="utf-8")) if multifactor_metrics_path.exists() else None
    )
    multifactor_metrics = multifactor_payload["metrics"] if multifactor_payload else None
    factor_pool = multifactor_payload.get("factors", []) if multifactor_payload else None
    weights_path = PATHS.artifacts / "multifactor_weights.csv"
    factor_weights = pd.read_csv(weights_path, index_col=0, parse_dates=True) if weights_path.exists() else None
    untimed_path = PATHS.artifacts / "multifactor_untimed_portfolio.csv"
    multifactor_untimed_result = pd.read_csv(untimed_path, parse_dates=["date"]).set_index("date") if untimed_path.exists() else None
    untimed_metrics_path = PATHS.artifacts / "multifactor_untimed_metrics.json"
    multifactor_untimed_metrics = (
        json.loads(untimed_metrics_path.read_text(encoding="utf-8"))["metrics"] if untimed_metrics_path.exists() else None
    )
    adoption_dirs = [
        path
        for path in (PATHS.artifacts / "agent_runs").iterdir()
        if path.is_dir() and (path / "adoption_review.csv").exists()
    ]
    adoption_dirs.sort(key=lambda path: (path / "adoption_review.csv").stat().st_mtime)
    adoption_review = None
    for adoption_dir in reversed(adoption_dirs):
        review_path = adoption_dir / "adoption_review.csv"
        if review_path.exists():
            adoption_review = pd.read_csv(review_path)
            break
    scheduler_state = None
    scheduler_state_path = PATHS.artifacts / "scheduler" / "state.json"
    if scheduler_state_path.exists():
        scheduler_state = json.loads(scheduler_state_path.read_text(encoding="utf-8"))
    output = generate_dashboard(
        unified,
        metrics["unified"],
        always_long,
        metrics["always_long"],
        benchmark,
        metrics["benchmark"],
        state,
        metrics["factor_expression"],
        metrics["timing_expressions"],
        data_summary,
        timing_summary,
        PATHS.artifacts / "dashboard.html",
        multifactor_result=multifactor_result,
        multifactor_metrics=multifactor_metrics,
        multifactor_untimed_result=multifactor_untimed_result,
        multifactor_untimed_metrics=multifactor_untimed_metrics,
        factor_weights=factor_weights,
        adoption_review=adoption_review,
        factor_details=adoption_review,
        scheduler_state=scheduler_state,
        alpha191_factors=alpha191_manifest(),
        factor_pool=factor_pool,
    )
    print(output)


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
    )
    summary = {
        "ledger": result["ledger"],
        "speed_prior": result.get("speed_prior"),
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

    serve(host=args.host, port=args.port, resume=args.resume, brain_dashboard_path=Path(args.brain_dashboard) if args.brain_dashboard else None)


def _run_scheduler(args: argparse.Namespace) -> None:
    from alpha_agent.scheduler import MiningScheduler

    scheduler = MiningScheduler(
        cooldown_seconds=args.cooldown,
        market_start=args.market_start,
        market_end=args.market_end,
        resume=args.resume,
        cycle_kwargs={
            "iterations": args.iterations,
            "candidates_per_expansion": args.candidates_per_expansion,
            "max_adoption_candidates": args.max_adoption_candidates,
            "max_variants": args.max_variants,
            "min_literature_score": args.min_literature_score,
            "min_ic_tstat": args.min_ic_tstat,
            "max_alpha191_corr": args.max_alpha191_corr,
        },
    )
    scheduler.start(args.mode, quota=args.quota)
    try:
        while True:
            time.sleep(5)
            status = scheduler.status()
            print(json.dumps(status, indent=2, ensure_ascii=False))
            if not status.get("thread_alive"):
                break
    except KeyboardInterrupt:
        scheduler.stop()


def _run_factor_agent(args: argparse.Namespace) -> None:
    data = load_research_data(PATHS.processed, require_macro=args.include_macro)
    sector_path = PATHS.processed / "security_sector.parquet"
    sector_map = pd.read_parquet(sector_path) if args.neutralize and sector_path.exists() else None
    if args.neutralize:
        history_path = PATHS.processed / "security_sector_history.parquet"
        if history_path.exists():
            sector_map = sector_map_as_of(pd.read_parquet(history_path), args.valid_end)
    client = _deepseek_client()
    output_dir = PATHS.artifacts / "agent_runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    evaluation, summary = run_factor_agent(
        client,
        data,
        output_dir,
        n_candidates=args.n_candidates,
        train_end=args.train_end,
        valid_start=args.valid_start,
        valid_end=args.valid_end,
        feedback=args.feedback,
        neutralize=args.neutralize,
        sector_map=sector_map,
        screen_alpha191=not args.no_alpha191,
        min_ic_tstat=args.min_ic_tstat,
        max_alpha191_corr=args.max_alpha191_corr,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(evaluation[["expression", "status", "valid_ic", "valid_rank_ic", "reason"]].to_string(index=False))


def _baseline(args: argparse.Namespace) -> None:
    intervals = pd.read_parquet(PATHS.processed / "universe_intervals.parquet")
    panel = pd.read_parquet(PATHS.processed / "price_panel.parquet")
    result, metrics = equal_weight_baseline(
        panel,
        intervals,
        args.start,
        args.end,
        cost_bps=args.cost_bps,
        delisting_assumption=args.delisting_assumption,
    )
    suffix = "" if args.delisting_assumption is None else f"_delisting_{args.delisting_assumption}"
    result.to_csv(PATHS.artifacts / f"static_baseline{suffix}.csv")
    (PATHS.artifacts / f"static_baseline{suffix}_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="alpha-agent")
    subparsers = parser.add_subparsers(dest="command", required=True)

    universe = subparsers.add_parser("build-universe")
    universe.add_argument("--refresh", action="store_true")
    universe.set_defaults(func=_build_universe)

    download = subparsers.add_parser("download-prices")
    download.add_argument("--start", default="2002-01-01")
    download.add_argument("--end", default="2026-08-18")
    download.add_argument("--limit", type=int, default=0)
    download.add_argument("--pause", type=float, default=0.2)
    download.add_argument("--tickers", nargs="+")
    download.set_defaults(func=_download_prices)

    sec = subparsers.add_parser("download-sec")
    sec.add_argument("--limit", type=int, default=0)
    sec.add_argument("--current-only", action="store_true")
    sec.add_argument("--pause", type=float, default=0.2)
    sec.add_argument("--tickers", nargs="+")
    sec.set_defaults(func=_download_sec)

    sec_facts = subparsers.add_parser("build-sec-facts")
    sec_facts.add_argument("--all-concepts", action="store_true")
    sec_facts.set_defaults(func=_build_sec_facts)

    fred = subparsers.add_parser("download-fred")
    fred.add_argument("--series", nargs="+", default=DEFAULT_SERIES)
    fred.add_argument("--start", default="2002-01-01")
    fred.add_argument("--end", default="2026-08-18")
    fred.add_argument("--pause", type=float, default=0.2)
    fred.add_argument("--allow-no-key-current", action="store_true")
    fred.set_defaults(func=_download_fred)

    fred_vintage = subparsers.add_parser("download-fred-vintage")
    fred_vintage.add_argument("--series", nargs="+", required=True)
    fred_vintage.add_argument("--as-of", required=True)
    fred_vintage.set_defaults(func=_download_fred_vintage)

    macro = subparsers.add_parser("build-macro-panel")
    macro.set_defaults(func=_build_macro_panel)

    panel = subparsers.add_parser("build-price-panel")
    panel.set_defaults(func=_build_price_panel)

    sector = subparsers.add_parser("build-sector-map")
    sector.set_defaults(func=_build_sector_map)

    coverage = subparsers.add_parser("coverage-report")
    coverage.set_defaults(func=_coverage_report)

    report = subparsers.add_parser("data-report")
    report.set_defaults(func=_data_report)

    agent = subparsers.add_parser("run-factor-agent")
    agent.add_argument("--n-candidates", type=int, default=5)
    agent.add_argument("--train-end", default="2019-12-31")
    agent.add_argument("--valid-start", default="2020-01-01")
    agent.add_argument("--valid-end", default="2024-12-31")
    agent.add_argument("--feedback", default=None)
    agent.add_argument("--include-macro", action="store_true")
    agent.add_argument("--neutralize", action="store_true")
    agent.add_argument("--no-alpha191", action="store_true")
    agent.add_argument("--min-ic-tstat", type=float, default=2.5758293035489004)
    agent.add_argument("--max-alpha191-corr", type=float, default=0.70)
    agent.set_defaults(func=_run_factor_agent)

    evolution = subparsers.add_parser("run-evolution")
    evolution.add_argument("--iterations", type=int, default=5)
    evolution.add_argument("--candidates-per-expansion", type=int, default=3)
    evolution.add_argument("--seed-count", type=int, default=3)
    evolution.add_argument("--seed-expression", default=None)
    evolution.add_argument("--neutralize", action="store_true")
    evolution.add_argument("--no-alpha191", action="store_true")
    evolution.add_argument("--min-ic-tstat", type=float, default=2.5758293035489004)
    evolution.add_argument("--max-alpha191-corr", type=float, default=0.70)
    evolution.set_defaults(func=_run_evolution)

    adoption = subparsers.add_parser("review-adoption")
    adoption.add_argument("--run-dir", default=None)
    adoption.add_argument("--max-candidates", type=int, default=5)
    adoption.add_argument("--min-literature-score", type=float, default=0.6)
    adoption.add_argument("--oos-start", default="2025-01-01")
    adoption.add_argument("--oos-end", default="2026-08-18")
    adoption.add_argument("--max-variants", type=int, default=8)
    adoption.add_argument("--no-quant-screen", action="store_true")
    adoption.add_argument("--min-ic-tstat", type=float, default=2.5758293035489004)
    adoption.add_argument("--max-alpha191-corr", type=float, default=0.70)
    adoption.set_defaults(func=_review_adoption)

    provisional = subparsers.add_parser("review-provisional")
    provisional.add_argument("--min-literature-score", type=float, default=0.6)
    provisional.add_argument("--max-variants", type=int, default=8)
    provisional.add_argument("--no-quant-screen", action="store_true")
    provisional.add_argument("--min-ic-tstat", type=float, default=2.5758293035489004)
    provisional.add_argument("--max-alpha191-corr", type=float, default=0.70)
    provisional.set_defaults(func=_review_provisional)

    market_state = subparsers.add_parser("build-market-state")
    market_state.add_argument("--factor-expression", default=None)
    market_state.set_defaults(func=_build_market_state)

    timing_agent = subparsers.add_parser("run-timing-agent")
    timing_agent.add_argument("--n-candidates", type=int, default=5)
    timing_agent.add_argument("--train-end", default="2019-12-31")
    timing_agent.add_argument("--valid-start", default="2020-01-01")
    timing_agent.add_argument("--valid-end", default="2021-12-31")
    timing_agent.add_argument("--cost-bps", type=float, default=10.0)
    timing_agent.add_argument("--feedback", default=None)
    timing_agent.set_defaults(func=_run_timing_agent)

    unified = subparsers.add_parser("run-unified-backtest")
    unified.add_argument("--start", default="2002-01-01")
    unified.add_argument("--end", default="2026-08-18")
    unified.add_argument("--top-k", type=int, default=50)
    unified.add_argument("--cost-bps", type=float, default=10.0)
    unified.add_argument("--rebalance", choices=["D", "W", "M"], default="W")
    unified.add_argument("--buffer-multiplier", type=float, default=2.0)
    unified.add_argument("--min-exposure", type=float, default=0.0)
    unified.add_argument("--timing-signals", type=int, default=3)
    unified.add_argument("--factor-expression", default=None)
    unified.add_argument("--neutralize", action="store_true")
    unified.add_argument("--holding-bonus", type=float, default=0.0)
    unified.set_defaults(func=_run_unified_backtest)

    multifactor = subparsers.add_parser("run-multifactor-backtest")
    multifactor.add_argument("--start", default="2002-01-01")
    multifactor.add_argument("--end", default="2026-08-18")
    multifactor.add_argument("--top-k", type=int, default=50)
    multifactor.add_argument("--cost-bps", type=float, default=10.0)
    multifactor.add_argument("--rebalance", choices=["D", "W", "M"], default="M")
    multifactor.add_argument("--buffer-multiplier", type=float, default=3.0)
    multifactor.add_argument("--min-exposure", type=float, default=0.5)
    multifactor.add_argument("--holding-bonus", type=float, default=0.05)
    multifactor.add_argument("--timing-signals", type=int, default=3)
    multifactor.add_argument("--no-timing", action="store_true")
    multifactor.add_argument("--ic-window", type=int, default=60)
    multifactor.add_argument("--max-factor-weight", type=float, default=0.5)
    multifactor.add_argument("--neutralize", action="store_true")
    multifactor.set_defaults(func=_run_multifactor_backtest)

    dashboard = subparsers.add_parser("build-dashboard")
    dashboard.set_defaults(func=_build_dashboard)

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
    brain_autonomy.add_argument("--max-probes", type=int, default=8)
    brain_autonomy.add_argument("--max-jobs", type=int, default=24)
    brain_autonomy.add_argument("--min-coverage", type=float, default=0.6)
    brain_autonomy.add_argument("--jobs", action="store_true", help="Also write a simulation job file")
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
    serve.add_argument("--resume", action="store_true")
    serve.add_argument("--brain-dashboard", default=None)
    serve.set_defaults(func=_serve_dashboard)

    scheduler = subparsers.add_parser("run-scheduler")
    scheduler.add_argument("--mode", choices=["continuous", "market_hours", "daily_quota"], default="continuous")
    scheduler.add_argument("--quota", type=int, default=3)
    scheduler.add_argument("--cooldown", type=float, default=60.0)
    scheduler.add_argument("--market-start", default="09:00")
    scheduler.add_argument("--market-end", default="15:00")
    scheduler.add_argument("--iterations", type=int, default=2)
    scheduler.add_argument("--candidates-per-expansion", type=int, default=3)
    scheduler.add_argument("--max-adoption-candidates", type=int, default=3)
    scheduler.add_argument("--max-variants", type=int, default=4)
    scheduler.add_argument("--min-literature-score", type=float, default=0.6)
    scheduler.add_argument("--min-ic-tstat", type=float, default=2.5758293035489004)
    scheduler.add_argument("--max-alpha191-corr", type=float, default=0.70)
    scheduler.add_argument("--resume", action="store_true")
    scheduler.set_defaults(func=_run_scheduler)

    baseline = subparsers.add_parser("baseline")
    baseline.add_argument("--start", default="2002-01-01")
    baseline.add_argument("--end", default="2026-08-18")
    baseline.add_argument("--cost-bps", type=float, default=10.0)
    baseline.add_argument("--delisting-assumption", type=float, default=None)
    baseline.set_defaults(func=_baseline)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
