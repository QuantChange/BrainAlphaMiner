from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from alpha_agent.brain.fields import field_prompt, load_catalog
from alpha_agent.brain.store import BRAIN_ROOT

BRAIN_FIELDS = """
Price/volume: close, open, high, low, volume, returns, cap, adv20, vwap
Fundamentals: operating_income, ebitda, enterprise_value, income, income_beforeextra,
net_income_adjusted, net_income_avg, net_profit_loss, assets, cogs, bookvalue_ps,
return_equity, eps, cashflow_op, debt, equity, current_assets, current_liabilities, capex
Options: implied_volatility_call_30, implied_volatility_put_30,
implied_volatility_call_120, implied_volatility_put_120, historical_volatility_120
Analyst/estimates: anl4_fs_detail_estimates_basic_qf_delay1_v4_nd_eps_mean,
anl4_fs_detail_estimates_advanced_af_nd_netprofit_mean,
anl4_fs_detail_estimates_basic_qf_delay1_v4_nd_sales_median,
anl4_epsr_flag, anl4_netprofit_flag, anl4_cfo_flag, anl4_fcf_flag,
anl4_ebitda_flag, anl4_adjusted_netincome_ft
Sentiment: scl12_sentiment, scl12_sentiment_fast_d1
"""

BRAIN_OPERATORS = """
Cross-sectional: rank(x), zscore(x), normalize(x), quantile(x), scale(x),
winsorize(x, std=3)
Time-series shaping: ts_mean(x, d), ts_std_dev(x, d), ts_zscore(x, d),
ts_rank(x, d), ts_scale(x, d), ts_quantile(x, d), ts_delta(x, d), ts_delay(x, d),
ts_av_diff(x, d), ts_product(x, d), ts_arg_max(x, d), ts_arg_min(x, d),
ts_decay_linear(x, d)
Time-series two-variable: ts_corr(x, y, d), ts_covariance(y, x, d),
ts_regression(y, x, d, lag=0, rettype=0) where rettype 0=residual 1=intercept
2=slope 3=fitted 4=SSE 5=SST 6=r-square 7=MSE 8=SE(beta) 9=SE(alpha)
Group: group_neutralize(x, group), group_rank(x, group), group_zscore(x, group),
group_scale(x, group), group_mean(x, weight, group), group_backfill(x, group, d)
Conditioning: if_else(condition, expr_true, expr_false) is a stateless switch;
trade_when(trigger, alpha, exit) is stateful and holds the previous value when the
trigger is false, which is what actually reduces turnover
Turnover control: hump(x, hump=0.01) - exactly one positional argument
Arithmetic: +, -, *, /, min(x, y), max(x, y), abs(x), log(x), sqrt(x), sign(x),
power(x, y), signed_power(x, y)
Comparison: >, <, >=, <=, ==, !=
Do NOT use regression_neut, vector_neut, ts_returns, ts_skewness, ts_kurtosis,
ts_decay_exp_window, clamp, truncate, keep, tanh or fraction: they exist on BRAIN
but are not accessible at this permission level and every simulation using them
fails immediately.
"""

SYSTEM_PROMPT = """
You are a senior quantitative researcher mining single-factor alphas for WorldQuant BRAIN.
Write only BRAIN Fast Expression language, using only the provided fields and operators.
The expression must produce one cross-sectional alpha per stock per day.
Do not use Python syntax, assignment-free pseudo code, future data, labels, or external data.
Prefer economically grounded, low-turnover, low-correlation ideas. Avoid clones of:
bookvalue_ps/close + return_equity + short-term illiquidity reversal;
positive-day breadth + CLV/volume reversal;
ts_rank(operating_income / cap, 125).
The objective is not raw single-factor Sharpe alone: prioritize positive marginal contribution to the active factor pool, low maximum correlation to active alphas, positive OOS behavior, and low turnover. A candidate that merely improves IS Sharpe but duplicates an active family is not useful.
To reduce correlation with the existing pool, prefer structures that strip shared information:
ts_regression(..., rettype=0) for time-series residualization and
ts_regression(..., rettype=2) for a sensitivity signal. To reduce turnover, prefer
ts_decay_linear, hump, or trade_when over a bare raw signal.
Use at most 2 time-series operators and 3 fields per alpha. Return JSON only.
"""

INVALID_LOCAL_OPERATOR = re.compile(r"(?<![A-Za-z0-9_])(delay|mean|std|sum)\s*\(")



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


def _clean_candidate(item: dict[str, Any]) -> dict[str, str] | None:
    required = {"family", "expression", "hypothesis", "rationale"}
    if not isinstance(item, dict) or not required.issubset(item):
        return None
    expression = str(item["expression"]).strip()
    if not expression or INVALID_LOCAL_OPERATOR.search(expression):
        return None
    return {
        "family": str(item["family"]).strip(),
        "expression": expression,
        "hypothesis": str(item["hypothesis"]).strip(),
        "rationale": str(item["rationale"]).strip(),
    }


def propose_brain_candidates(
    client: Any,
    n_candidates: int = 5,
    feedback: str | None = None,
    output_dir: Path | None = None,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    user_prompt = f"""
Generate {n_candidates} diverse single-factor BRAIN Fast Expression candidates.

Available fields:
{BRAIN_FIELDS}

BRAIN semantic field catalog (prefer high-coverage MATRIX fields; do not use VECTOR/GROUP/event fields):
{field_prompt(load_catalog(), limit=120)}

Allowed operators:
{BRAIN_OPERATORS}

Prior feedback:
{feedback or "No prior feedback. Explore different economic mechanisms."}

Each candidate must contain:
- family: short family label
- expression: one valid BRAIN Fast Expression
- hypothesis: testable economic mechanism
- rationale: why the expression captures it and why it should be distinct

Return:
{{"candidates": [{{"family": "...", "expression": "...", "hypothesis": "...", "rationale": "..."}}]}}
"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    content, usage = client.chat(
        messages,
        temperature=0.7,
        max_tokens=3000,
        json_mode=True,
        thinking=False,
    )
    payload = _extract_json(content)
    raw_candidates = payload.get("candidates")
    if not isinstance(raw_candidates, list):
        raise ValueError("model response must contain a candidates list")
    candidates = []
    rejected = []
    for item in raw_candidates:
        cleaned = _clean_candidate(item)
        if cleaned is None:
            rejected.append(item)
        else:
            candidates.append(cleaned)
    if not candidates:
        raise ValueError("no valid BRAIN candidates returned")
    summary = {
        "n_requested": n_candidates,
        "n_valid": len(candidates),
        "n_rejected": len(rejected),
        "usage": usage.__dict__ if hasattr(usage, "__dict__") else str(usage),
    }
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "proposal_raw.json").write_text(content, encoding="utf-8")
        (output_dir / "candidates.json").write_text(
            json.dumps(candidates, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (output_dir / "run_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return candidates, summary


def default_output_dir() -> Path:
    from datetime import datetime

    return BRAIN_ROOT / "candidates" / datetime.now().strftime("%Y%m%d_%H%M%S")
