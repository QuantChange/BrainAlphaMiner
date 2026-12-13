from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from alpha_agent.agents.factor_agent import (
    IC_TSTAT_99,
    MAX_ALPHA191_CORR,
    build_factor_panels,
    evaluate_candidates,
)
from alpha_agent.data.loader import ResearchData
from alpha_agent.factors.alpha191 import Alpha191Library, build_alpha191_library
from alpha_agent.robustness import evaluate_robustness

QUANT_FIELDS = [
    "valid_ic",
    "valid_rank_ic",
    "valid_icir",
    "valid_rank_icir",
    "valid_days",
    "valid_ic_tstat",
    "valid_ic_pvalue",
    "valid_ic_significant_99",
    "valid_rank_ic_tstat",
    "valid_rank_ic_pvalue",
    "valid_quintile_q1",
    "valid_quintile_q2",
    "valid_quintile_q3",
    "valid_quintile_q4",
    "valid_quintile_q5",
    "valid_quintile_days",
    "valid_quintile_spread",
    "valid_quintile_monotonic",
    "valid_top50_excess_ann",
    "valid_top50_excess_sharpe",
    "coverage",
    "complexity",
    "alpha191_checked",
    "alpha191_max_corr",
    "alpha191_top_name",
    "alpha191_top_family",
    "alpha191_top_corr",
    "alpha191_mean_abs_corr",
    "alpha191_n_factors",
    "alpha191_n_days",
]


def run_adoption_review(
    data: ResearchData,
    candidates: list[dict[str, str]],
    literature_agent: Any,
    output_dir: Path,
    min_literature_score: float = 0.6,
    train_end: str = "2019-12-31",
    valid_start: str = "2020-01-01",
    valid_end: str = "2024-12-31",
    oos_start: str = "2025-01-01",
    oos_end: str = "2026-08-18",
    max_variants: int = 20,
    robustness_fn: Callable[..., dict[str, Any]] = evaluate_robustness,
    screen_quant: bool = True,
    alpha191_library: Alpha191Library | None = None,
    min_ic_tstat: float = IC_TSTAT_99,
    max_alpha191_corr: float = MAX_ALPHA191_CORR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    panels = build_factor_panels(data)
    if screen_quant and alpha191_library is None:
        alpha191_library = build_alpha191_library(
            panels,
            valid_start,
            valid_end,
            cache_dir=output_dir.parent / "alpha191_cache",
        )
    reviews = []
    for candidate in candidates:
        record: dict[str, Any] = {
            "family": candidate.get("family", ""),
            "expression": candidate.get("expression", ""),
            "hypothesis": candidate.get("hypothesis", ""),
            "literature_score": 0.0,
            "literature_decision": "not_reviewed",
            "literature_summary": "",
            "supporting_papers": [],
            "contradicting_papers": [],
            "quant_gate_passed": True,
            "quant_reason": "",
        }
        if screen_quant:
            quant = evaluate_candidates(
                [candidate],
                panels,
                train_end,
                valid_start,
                valid_end,
                alpha191_library=alpha191_library,
                min_ic_tstat=min_ic_tstat,
                max_alpha191_corr=max_alpha191_corr,
            )
            quant_row = quant.iloc[0].to_dict()
            # Guard against a rare transient all-zero forward-return panel that
            # would otherwise look like "insufficient validation days".
            if float(quant_row.get("valid_days", 0) or 0) == 0 and float(quant_row.get("coverage", 0) or 0) > 0.5:
                panels = build_factor_panels(data)
                quant = evaluate_candidates(
                    [candidate],
                    panels,
                    train_end,
                    valid_start,
                    valid_end,
                    alpha191_library=alpha191_library,
                    min_ic_tstat=min_ic_tstat,
                    max_alpha191_corr=max_alpha191_corr,
                )
                quant_row = quant.iloc[0].to_dict()
            record["quant_gate_passed"] = quant_row.get("status") == "accepted"
            record["quant_reason"] = quant_row.get("reason", "")
            for field in QUANT_FIELDS:
                if field in quant_row:
                    record[field] = quant_row[field]
        if not record["quant_gate_passed"]:
            record.update(
                {
                    "robustness_passed": None,
                    "adoption_status": "rejected",
                    "rejection_reason": f"quant gate: {record['quant_reason']}",
                }
            )
            reviews.append(record)
            continue

        literature = literature_agent.review(candidate)
        record.update(
            {
                "literature_score": literature.get("economic_score", 0.0),
                "literature_decision": literature.get("decision", "reject"),
                "literature_summary": literature.get("evidence_summary", ""),
                "supporting_papers": literature.get("supporting_papers", []),
                "contradicting_papers": literature.get("contradicting_papers", []),
            }
        )
        if float(record["literature_score"]) < min_literature_score:
            record.update(
                {
                    "robustness_passed": None,
                    "adoption_status": "rejected",
                    "rejection_reason": f"literature score {record['literature_score']:.2f} < {min_literature_score:.2f}",
                }
            )
            reviews.append(record)
            continue

        robustness = robustness_fn(
            candidate,
            panels,
            train_end,
            valid_start,
            valid_end,
            oos_start,
            oos_end,
            max_variants=max_variants,
        )
        record.update(
            {
                "robustness_passed": bool(robustness.get("passed")),
                "robustness_reasons": robustness.get("reasons", []),
                "n_variants": robustness.get("n_variants", 0),
                "positive_ic_ratio": robustness.get("positive_ic_ratio", 0.0),
                "positive_top50_sharpe_ratio": robustness.get("positive_top50_sharpe_ratio", 0.0),
                "base_valid_ic": robustness.get("base_validation", {}).get("valid_ic", 0.0),
                "base_valid_top50_sharpe": robustness.get("base_validation", {}).get("valid_top50_sharpe", 0.0),
                "base_oos_ic": robustness.get("base_oos", {}).get("oos_ic", 0.0),
                "base_oos_top50_sharpe": robustness.get("base_oos", {}).get("oos_top50_sharpe", 0.0),
                "adoption_status": "adopted" if robustness.get("passed") else "rejected",
                "rejection_reason": "" if robustness.get("passed") else "; ".join(robustness.get("reasons", [])),
            }
        )
        reviews.append(record)
        (output_dir / f"robustness_{candidate.get('family', 'factor')}.json").write_text(
            json.dumps(robustness, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )

    review_frame = pd.DataFrame(reviews)
    if review_frame.empty:
        review_frame = pd.DataFrame(
            columns=[
                "family",
                "expression",
                "hypothesis",
                "literature_score",
                "quant_gate_passed",
                "quant_reason",
                "robustness_passed",
                "adoption_status",
                "rejection_reason",
            ]
        )
    review_frame.to_csv(output_dir / "adoption_review.csv", index=False)
    if review_frame.empty:
        n_adopted = 0
        n_rejected_quant = 0
        n_rejected_literature = 0
        n_rejected_robustness = 0
    else:
        rejected = review_frame["adoption_status"] == "rejected"
        quant_passed = review_frame["quant_gate_passed"].fillna(False).astype(bool)
        literature_passed = review_frame["literature_score"] >= min_literature_score
        n_adopted = int((review_frame["adoption_status"] == "adopted").sum())
        n_rejected_quant = int((rejected & ~quant_passed).sum())
        n_rejected_literature = int((rejected & quant_passed & ~literature_passed).sum())
        n_rejected_robustness = int((rejected & quant_passed & literature_passed).sum())
    summary = {
        "n_candidates": len(reviews),
        "n_adopted": n_adopted,
        "n_rejected_quant": n_rejected_quant,
        "n_rejected_literature": n_rejected_literature,
        "n_rejected_robustness": n_rejected_robustness,
        "min_literature_score": min_literature_score,
        "min_ic_tstat": min_ic_tstat,
        "max_alpha191_corr": max_alpha191_corr,
        "alpha191_checked": bool(screen_quant and alpha191_library is not None),
        "validation": [valid_start, valid_end],
        "oos": [oos_start, oos_end],
    }
    (output_dir / "adoption_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return review_frame, summary
