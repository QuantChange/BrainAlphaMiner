from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alpha_agent.data.loader import ResearchData
from alpha_agent.evaluation.factors import factor_metrics, quintile_returns
from alpha_agent.evaluation.metrics import performance_metrics
from alpha_agent.factors.alpha191 import (
    Alpha191Library,
    alpha191_correlations,
    build_alpha191_library,
)
from alpha_agent.factors.dsl import evaluate_factor, factor_summary, parse_factor
from alpha_agent.factors.exposure import build_style_exposures, neutralize_cross_section
from alpha_agent.factors.returns import clean_returns

IC_TSTAT_99 = 2.5758293035489004
MAX_ALPHA191_CORR = 0.70

OPERATOR_DOC = """
Allowed operators:
- rank(x): cross-sectional percentile rank centered at 0
- zscore(x): cross-sectional z-score
- delay(x, n), delta(x, n)
- mean(x, n), std(x, n), sum(x, n), min(x, n), max(x, n)
- corr(x, y, n), cov(x, y, n)
- abs(x), log(x), sign(x)
Arithmetic: +, -, *, /, **. Only numeric constants are allowed.
Note: vwap is a typical-price proxy (high+low+close)/3 because free daily data has no intraday VWAP.
"""


def build_factor_panels(data: ResearchData) -> dict[str, pd.DataFrame]:
    price = data.price_panel
    panels: dict[str, pd.DataFrame] = {}
    for field in ("open", "high", "low", "close", "adjclose", "volume", "vwap"):
        if field in price.columns:
            panels[field] = price.pivot(index="date", columns="ticker", values=field).sort_index()
    if "vwap" not in panels and {"high", "low", "close"}.issubset(panels):
        panels["vwap"] = (panels["high"] + panels["low"] + panels["close"]) / 3.0
    if "adjclose" in panels:
        panels["returns"] = clean_returns(panels["adjclose"].pct_change(fill_method=None))
    return panels


def build_schema_prompt(panels: dict[str, pd.DataFrame]) -> str:
    fields = ", ".join(sorted(panels))
    return f"Available fields: {fields}\n{OPERATOR_DOC}"


def build_proposal_messages(
    panels: dict[str, pd.DataFrame],
    n_candidates: int = 5,
    feedback: str | None = None,
) -> list[dict[str, str]]:
    system = (
        "You are a quantitative research agent. Propose novel, simple, executable formulaic alpha factors. "
        "Use only the provided fields and operators. Do not use future information, dates, labels, or external data. "
        "Optimize for a top-50 long-only portfolio versus an equal-weight market benchmark; IC alone is insufficient. "
        "A candidate must survive a 99% two-sided IC t-test, strictly monotonic five-bucket forward returns, "
        "and low correlation with common Alpha191-style factors. Avoid plain short-term reversal, momentum, "
        "volume-price, and volatility clones already covered by that library. Return JSON only."
    )
    schema = build_schema_prompt(panels)
    feedback_text = feedback or "No prior feedback. Start with diverse price-volume hypotheses."
    user = f"""
Generate {n_candidates} candidate factors.

{schema}

Prior feedback:
{feedback_text}

Each candidate must contain:
- hypothesis: a testable market mechanism
- expression: one safe DSL expression
- family: a short factor family label
- rationale: why the expression captures the hypothesis

Return:
{{"candidates": [{{"hypothesis": "...", "expression": "...", "family": "...", "rationale": "..."}}]}}
"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_candidates(content: str) -> list[dict[str, str]]:
    payload = json.loads(content)
    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("Response must contain a candidates list")
    required = {"hypothesis", "expression", "family", "rationale"}
    cleaned: list[dict[str, str]] = []
    for item in candidates:
        if not isinstance(item, dict) or not required.issubset(item):
            raise ValueError("Each candidate must contain hypothesis, expression, family, and rationale")
        cleaned.append({key: str(item[key]) for key in required})
    return cleaned


def _topk_excess_metrics(factor_values: pd.DataFrame, forward_returns: pd.DataFrame, top_k: int = 50) -> dict[str, float]:
    excess_returns = []
    for date in factor_values.index:
        ranked = factor_values.loc[date].dropna().sort_values(ascending=False)
        returns_today = forward_returns.loc[date].dropna()
        selected = [ticker for ticker in ranked.head(top_k).index if ticker in returns_today.index]
        if not selected or returns_today.empty:
            excess_returns.append(np.nan)
            continue
        excess_returns.append(float(returns_today.loc[selected].mean() - returns_today.mean()))
    excess = pd.Series(excess_returns, index=factor_values.index).dropna()
    if excess.empty:
        return {"annualized_excess": 0.0, "excess_sharpe": 0.0, "excess_hit_rate": 0.0}
    nav = (1.0 + excess).cumprod()
    metrics = performance_metrics(nav)
    return {
        "annualized_excess": metrics["annualized_return"],
        "excess_sharpe": metrics["sharpe"],
        "excess_hit_rate": float((excess > 0).mean()),
    }


def evaluate_candidates(
    candidates: list[dict[str, str]],
    panels: dict[str, pd.DataFrame],
    train_end: str,
    valid_start: str,
    valid_end: str,
    existing_factors: dict[str, pd.DataFrame] | None = None,
    exposures: dict[str, pd.DataFrame] | None = None,
    sector_map: pd.DataFrame | None = None,
    neutralize: bool = False,
    alpha191_library: Alpha191Library | None = None,
    min_ic_tstat: float = IC_TSTAT_99,
    max_alpha191_corr: float = MAX_ALPHA191_CORR,
) -> pd.DataFrame:
    forward_returns = panels["returns"].shift(-1)
    records: list[dict[str, object]] = []
    empty_alpha191 = {
        "max_abs_mean_corr": 0.0,
        "top_name": "",
        "top_family": "",
        "top_corr": 0.0,
        "mean_abs_corr": 0.0,
        "n_factors": 0,
        "n_days": 0,
    }
    for candidate in candidates:
        record: dict[str, object] = {
            **candidate,
            "status": "rejected",
            "reason": "",
        }
        try:
            parsed = parse_factor(candidate["expression"])
            values = evaluate_factor(candidate["expression"], panels)
            if neutralize and exposures:
                values = neutralize_cross_section(values, exposures, sector_map)
            train_values = values.loc[: pd.Timestamp(train_end)]
            valid_values = values.loc[pd.Timestamp(valid_start) : pd.Timestamp(valid_end)]
            valid_returns = forward_returns.loc[valid_values.index]
            train_metrics = factor_metrics(train_values, forward_returns.loc[train_values.index])
            valid_metrics = factor_metrics(valid_values, valid_returns)
            valid_quintiles = quintile_returns(valid_values, valid_returns)
            top_k = max(1, min(50, len(valid_values.columns) // 10))
            valid_long_only = _topk_excess_metrics(valid_values, valid_returns, top_k)
            summary = factor_summary(candidate["expression"], valid_values)
            alpha191 = (
                alpha191_correlations(valid_values, alpha191_library)
                if alpha191_library is not None
                else empty_alpha191
            )

            max_correlation = 0.0
            if existing_factors:
                for existing in existing_factors.values():
                    existing_valid = existing.loc[valid_values.index]
                    correlation = valid_values.corrwith(existing_valid, axis=1).replace([np.inf, -np.inf], np.nan).dropna()
                    if not correlation.empty:
                        max_correlation = max(max_correlation, abs(float(correlation.mean())))

            bucket_returns = valid_quintiles["bucket_returns"]
            ic_positive = valid_metrics["ic"] > 0
            quintile_monotonic = bool(
                valid_quintiles["quintile_monotonic_up"] if ic_positive else valid_quintiles["quintile_monotonic_down"]
            )
            record.update(
                {
                    "fields": ",".join(parsed.fields),
                    "operators": ",".join(parsed.operators),
                    "complexity": parsed.complexity,
                    "coverage": summary["coverage"],
                    "train_ic": train_metrics["ic"],
                    "train_rank_ic": train_metrics["rank_ic"],
                    "valid_ic": valid_metrics["ic"],
                    "valid_rank_ic": valid_metrics["rank_ic"],
                    "valid_icir": valid_metrics["icir"],
                    "valid_rank_icir": valid_metrics["rank_icir"],
                    "valid_days": valid_metrics["n_days"],
                    "valid_ic_tstat": valid_metrics["ic_tstat"],
                    "valid_ic_pvalue": valid_metrics["ic_pvalue"],
                    "valid_ic_significant_99": valid_metrics["ic_significant_99"],
                    "valid_rank_ic_tstat": valid_metrics["rank_ic_tstat"],
                    "valid_rank_ic_pvalue": valid_metrics["rank_ic_pvalue"],
                    "valid_rank_ic_significant_99": valid_metrics["rank_ic_significant_99"],
                    "valid_quintile_q1": bucket_returns[0],
                    "valid_quintile_q2": bucket_returns[1],
                    "valid_quintile_q3": bucket_returns[2],
                    "valid_quintile_q4": bucket_returns[3],
                    "valid_quintile_q5": bucket_returns[4],
                    "valid_quintile_days": valid_quintiles["bucket_days"],
                    "valid_quintile_spread": valid_quintiles["quintile_spread"],
                    "valid_quintile_monotonic": quintile_monotonic,
                    "valid_top50_excess_ann": valid_long_only["annualized_excess"],
                    "valid_top50_excess_sharpe": valid_long_only["excess_sharpe"],
                    "valid_top50_excess_hit": valid_long_only["excess_hit_rate"],
                    "max_correlation": max_correlation,
                    "alpha191_checked": alpha191_library is not None,
                    "alpha191_max_corr": alpha191["max_abs_mean_corr"],
                    "alpha191_top_name": alpha191["top_name"],
                    "alpha191_top_family": alpha191["top_family"],
                    "alpha191_top_corr": alpha191["top_corr"],
                    "alpha191_mean_abs_corr": alpha191["mean_abs_corr"],
                    "alpha191_n_factors": alpha191["n_factors"],
                    "alpha191_n_days": alpha191["n_days"],
                }
            )
            if valid_metrics["n_days"] < 20:
                record["reason"] = "insufficient validation days"
            elif summary["coverage"] < 0.5:
                record["reason"] = "low validation coverage"
            elif max_correlation >= 0.99:
                record["reason"] = "redundant with existing factor"
            elif valid_metrics["ic"] <= 0 or valid_metrics["rank_ic"] <= 0:
                record["reason"] = "non-positive validation IC/RankIC"
            elif valid_metrics["ic_tstat"] < min_ic_tstat:
                record["reason"] = f"IC t-stat {valid_metrics['ic_tstat']:.2f} below 99% two-sided threshold {min_ic_tstat:.2f}"
            elif int(valid_quintiles["bucket_days"]) < 20:
                record["reason"] = "insufficient quintile test days"
            elif not quintile_monotonic:
                record["reason"] = "quintile returns are not strictly monotonic"
            elif alpha191_library is not None and float(alpha191["max_abs_mean_corr"]) > max_alpha191_corr:
                record["reason"] = (
                    f"Alpha191 correlation {float(alpha191['max_abs_mean_corr']):.3f} above limit {max_alpha191_corr:.2f} "
                    f"({alpha191['top_name']})"
                )
            elif valid_metrics["icir"] <= 0:
                record["reason"] = "non-positive validation ICIR"
            elif valid_long_only["excess_sharpe"] <= 0:
                record["reason"] = "non-positive long-only excess Sharpe"
            else:
                record["status"] = "accepted"
                record["score"] = (
                    0.35 * valid_metrics["rank_ic"]
                    + 0.35 * valid_long_only["excess_sharpe"]
                    + 0.15 * valid_metrics["ic"]
                    + 0.05 * min(float(valid_metrics["ic_tstat"]), 4.0) / 4.0
                    - 0.02 * parsed.complexity / 80.0
                    - 0.15 * max_correlation
                    - 0.15 * float(alpha191["max_abs_mean_corr"])
                )
        except Exception as exc:  # noqa: BLE001 - invalid LLM candidates are recorded, not fatal
            record["reason"] = str(exc)
        records.append(record)
    return pd.DataFrame(records)


def run_factor_agent(
    client: Any,
    data: ResearchData,
    output_dir: Path,
    n_candidates: int = 5,
    train_end: str = "2019-12-31",
    valid_start: str = "2020-01-01",
    valid_end: str = "2024-12-31",
    feedback: str | None = None,
    neutralize: bool = False,
    sector_map: pd.DataFrame | None = None,
    screen_alpha191: bool = True,
    min_ic_tstat: float = IC_TSTAT_99,
    max_alpha191_corr: float = MAX_ALPHA191_CORR,
) -> tuple[pd.DataFrame, dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    panels = build_factor_panels(data)
    exposures = build_style_exposures(data) if neutralize else None
    alpha191_library = (
        build_alpha191_library(
            panels,
            valid_start,
            valid_end,
            cache_dir=output_dir.parent / "alpha191_cache",
        )
        if screen_alpha191
        else None
    )
    messages = build_proposal_messages(panels, n_candidates=n_candidates, feedback=feedback)
    content, usage = client.chat(messages, temperature=0.7, max_tokens=3000, json_mode=True, thinking=False)
    (output_dir / "proposal_raw.json").write_text(content, encoding="utf-8")
    candidates = parse_candidates(content)
    (output_dir / "candidates.json").write_text(
        json.dumps(candidates, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    evaluation = evaluate_candidates(
        candidates,
        panels,
        train_end,
        valid_start,
        valid_end,
        exposures=exposures,
        sector_map=sector_map,
        neutralize=neutralize,
        alpha191_library=alpha191_library,
        min_ic_tstat=min_ic_tstat,
        max_alpha191_corr=max_alpha191_corr,
    )
    evaluation.to_csv(output_dir / "evaluation.csv", index=False)
    summary = {
        "n_candidates": len(candidates),
        "n_accepted": int((evaluation["status"] == "accepted").sum()),
        "usage": usage.__dict__,
        "train_end": train_end,
        "valid_start": valid_start,
        "valid_end": valid_end,
        "alpha191_checked": alpha191_library is not None,
        "min_ic_tstat": min_ic_tstat,
        "max_alpha191_corr": max_alpha191_corr,
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return evaluation, summary
