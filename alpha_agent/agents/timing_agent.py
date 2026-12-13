from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alpha_agent.evaluation.metrics import performance_metrics
from alpha_agent.factors.timing_dsl import TIMING_FIELDS, evaluate_timing_expression, timing_summary

TIMING_OPERATOR_DOC = """
Allowed timing operators:
- delta(x, n), mean(x, n), std(x, n)
- zscore(x, n): rolling time-series z-score
- rank(x, n): rolling time-series percentile rank centered at 0
- ema(x, n)
- abs(x), log(x), sign(x)
Arithmetic: +, -, *, /, **. Only numeric constants are allowed.
"""


def build_timing_messages(
    state: pd.DataFrame,
    n_candidates: int = 5,
    feedback: str | None = None,
) -> list[dict[str, str]]:
    available = [field for field in sorted(TIMING_FIELDS) if field in state.columns]
    system = (
        "You are a quantitative timing agent. Propose simple, executable time-series state signals "
        "that predict whether a top-50 long-only alpha portfolio will outperform the equal-weight market "
        "over the next five trading days. Use only the provided fields and operators. Do not use future "
        "information or dates. Return JSON only."
    )
    feedback_text = feedback or "No prior feedback. Start with diverse market-state and factor-endogenous hypotheses."
    user = f"""
Generate {n_candidates} timing candidates.

Available fields: {', '.join(available)}
{TIMING_OPERATOR_DOC}

Prior feedback:
{feedback_text}

Each candidate must contain:
- hypothesis: a testable timing mechanism
- expression: one safe timing DSL expression
- family: a short timing family label
- rationale: why the signal should predict future factor performance

Return:
{{"candidates": [{{"hypothesis": "...", "expression": "...", "family": "...", "rationale": "..."}}]}}
"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_timing_candidates(content: str) -> list[dict[str, str]]:
    payload = json.loads(content)
    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("Response must contain a candidates list")
    required = {"hypothesis", "expression", "family", "rationale"}
    return [
        {key: str(item[key]) for key in required}
        for item in candidates
        if isinstance(item, dict) and required.issubset(item)
    ]


def _strategy_metrics(
    signal: pd.Series,
    factor_return: pd.Series,
    start_date: str,
    end_date: str,
    cost_bps: float,
    smoothing: int = 5,
) -> dict[str, float]:
    aligned = pd.concat([signal.rename("signal"), factor_return.rename("factor_return")], axis=1).dropna()
    aligned = aligned.loc[pd.Timestamp(start_date) : pd.Timestamp(end_date)]
    if aligned.empty:
        return {}
    rolling_mean = aligned["signal"].rolling(20, min_periods=10).mean()
    rolling_std = aligned["signal"].rolling(20, min_periods=10).std().replace(0, np.nan)
    zscore = (aligned["signal"] - rolling_mean) / rolling_std
    raw_exposure = 0.5 + 0.5 * np.tanh(zscore)
    exposure = raw_exposure.rolling(smoothing, min_periods=1).mean().shift(1).fillna(0.5)
    strategy_return = exposure * aligned["factor_return"]
    cost = exposure.diff().abs().fillna(0) * cost_bps / 10_000.0
    net_return = strategy_return - cost
    nav = (1.0 + net_return).cumprod()
    metrics = performance_metrics(nav)
    metrics.update(
        {
            "hit_rate": float((net_return > 0).mean()),
            "average_exposure": float(exposure.mean()),
            "turnover": float(exposure.diff().abs().mean()),
            "total_cost": float(cost.sum()),
        }
    )
    return metrics


def evaluate_timing_candidates(
    candidates: list[dict[str, str]],
    state: pd.DataFrame,
    train_end: str,
    valid_start: str,
    valid_end: str,
    cost_bps: float = 10.0,
) -> pd.DataFrame:
    fields = {field: state[field] for field in TIMING_FIELDS if field in state.columns}
    target_column = "factor_top50_excess_return" if "factor_top50_excess_return" in state.columns else "factor_ls_return"
    factor_return = state[target_column]
    forward_5d = factor_return.rolling(5, min_periods=5).sum().shift(-4)
    records: list[dict[str, object]] = []
    for candidate in candidates:
        record: dict[str, object] = {**candidate, "status": "rejected", "reason": ""}
        try:
            signal = evaluate_timing_expression(candidate["expression"], fields)
            train_signal = signal.loc[: pd.Timestamp(train_end)]
            valid_signal = signal.loc[pd.Timestamp(valid_start) : pd.Timestamp(valid_end)]
            train_corr = train_signal.corr(forward_5d.loc[train_signal.index])
            valid_corr = valid_signal.corr(forward_5d.loc[valid_signal.index])
            valid_spearman = valid_signal.corr(forward_5d.loc[valid_signal.index], method="spearman")
            strategy = _strategy_metrics(valid_signal, factor_return, valid_start, valid_end, cost_bps)
            summary = timing_summary(candidate["expression"], valid_signal)
            record.update(
                {
                    "fields": ",".join(summary["fields"]),
                    "operators": ",".join(summary["operators"]),
                    "complexity": summary["complexity"],
                    "coverage": summary["coverage"],
                    "autocorr_1": summary["autocorr_1"],
                    "train_corr_5d": train_corr,
                    "valid_corr_5d": valid_corr,
                    "valid_spearman_5d": valid_spearman,
                    "strategy_sharpe": strategy.get("sharpe", 0.0),
                    "strategy_return": strategy.get("cumulative_return", 0.0),
                    "strategy_mdd": strategy.get("max_drawdown", 0.0),
                    "hit_rate": strategy.get("hit_rate", 0.0),
                    "average_exposure": strategy.get("average_exposure", 0.0),
                    "turnover": strategy.get("turnover", 0.0),
                }
            )
            if summary["coverage"] < 0.8:
                record["reason"] = "low validation coverage"
            elif summary["std"] == 0:
                record["reason"] = "constant signal"
            elif valid_corr <= 0.02 or valid_spearman <= 0:
                record["reason"] = "weak or negative forward-return correlation"
            elif strategy.get("sharpe", 0.0) <= 0:
                record["reason"] = "non-positive timing strategy Sharpe"
            else:
                record["status"] = "accepted"
                record["score"] = (
                    valid_corr
                    + 0.5 * valid_spearman
                    + 0.2 * strategy.get("sharpe", 0.0)
                    - 0.02 * summary["complexity"] / 80.0
                )
        except Exception as exc:  # noqa: BLE001 - invalid candidates are recorded, not fatal
            record["reason"] = str(exc)
        records.append(record)
    return pd.DataFrame(records)


def run_timing_agent(
    client: Any,
    state: pd.DataFrame,
    output_dir: Path,
    n_candidates: int = 5,
    train_end: str = "2019-12-31",
    valid_start: str = "2020-01-01",
    valid_end: str = "2021-12-31",
    feedback: str | None = None,
    cost_bps: float = 10.0,
) -> tuple[pd.DataFrame, dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    messages = build_timing_messages(state, n_candidates=n_candidates, feedback=feedback)
    content, usage = client.chat(messages, temperature=0.7, max_tokens=3000, json_mode=True, thinking=False)
    (output_dir / "proposal_raw.json").write_text(content, encoding="utf-8")
    candidates = parse_timing_candidates(content)
    (output_dir / "candidates.json").write_text(json.dumps(candidates, indent=2, ensure_ascii=False), encoding="utf-8")
    evaluation = evaluate_timing_candidates(candidates, state, train_end, valid_start, valid_end, cost_bps)
    evaluation.to_csv(output_dir / "evaluation.csv", index=False)
    summary = {
        "n_candidates": len(candidates),
        "n_accepted": int((evaluation["status"] == "accepted").sum()),
        "usage": usage.__dict__,
        "train_end": train_end,
        "valid_start": valid_start,
        "valid_end": valid_end,
    }
    (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return evaluation, summary
