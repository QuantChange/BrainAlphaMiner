from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from alpha_agent.brain.statistics import annualized_sharpe, daily_returns_from_pnl
from alpha_agent.brain.store import load_pnl

COST_BPS = (5.0, 10.0, 20.0)


def _drawdown(returns: pd.Series) -> pd.Series:
    nav = (1.0 + returns.fillna(0.0)).cumprod()
    return nav / nav.cummax() - 1.0


def stress_metrics(rows: list[tuple[str, float]], book_size: float, metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    metrics = metrics or {}
    returns = daily_returns_from_pnl(rows, book_size)
    if returns.empty:
        return {"available": False, "reason": "empty PnL"}
    turnover = float(metrics.get("turnover") or 0.0)
    margin = metrics.get("margin")
    cost_results: dict[str, Any] = {}
    for bps in COST_BPS:
        daily_cost = turnover * bps / 10_000.0
        net = returns - daily_cost
        cost_results[f"{bps:g}bps"] = {
            "annualized_sharpe": annualized_sharpe(net),
            "annualized_return": float((1.0 + net).prod() ** (252.0 / len(net)) - 1.0) if len(net) else None,
            "daily_cost": daily_cost,
        }
    rolling_vol = returns.rolling(20, min_periods=10).std()
    threshold = float(rolling_vol.quantile(0.75)) if rolling_vol.notna().any() else None
    high_vol = returns[rolling_vol >= threshold] if threshold is not None else pd.Series(dtype=float)
    low_vol = returns[rolling_vol < threshold] if threshold is not None else pd.Series(dtype=float)
    drawdown = _drawdown(returns)
    tail = returns[returns <= returns.quantile(0.05)] if len(returns) >= 20 else pd.Series(dtype=float)
    return {
        "available": True,
        "n_obs": int(len(returns)),
        "cost_stress": cost_results,
        "regime_proxy": {
            "high_vol_threshold": threshold,
            "high_vol_sharpe": annualized_sharpe(high_vol),
            "low_vol_sharpe": annualized_sharpe(low_vol),
            "high_vol_days": int(len(high_vol)),
            "low_vol_days": int(len(low_vol)),
        },
        "tail": {
            "worst_5pct_mean": float(tail.mean()) if not tail.empty else None,
            "max_drawdown": float(drawdown.min()) if not drawdown.empty else None,
            "skew": float(returns.skew()) if len(returns) > 3 else None,
            "kurtosis": float(returns.kurtosis()) if len(returns) > 3 else None,
        },
        "capacity": {
            "estimable": False,
            "reason": "BRAIN PnL recordset has no ADV/volume; capacity requires market liquidity data.",
            "book_size": book_size,
            "long_count": metrics.get("longCount"),
            "short_count": metrics.get("shortCount"),
            "turnover": turnover,
            "margin": margin,
            "break_even_cost_bps": float(margin) * 10_000.0 if margin is not None else None,
        },
    }


def apply_stress(registry: dict[str, Any], pnl_root: Any) -> dict[str, Any]:
    available = 0
    for alpha in registry.get("alphas", []):
        if not isinstance(alpha, dict) or not alpha.get("pnl_path"):
            alpha["stress"] = {"available": False, "reason": "no PnL"}
            continue
        try:
            rows = load_pnl(str(alpha["pnl_path"]), root=pnl_root)
        except FileNotFoundError:
            alpha["stress"] = {"available": False, "reason": "PnL file missing"}
            continue
        alpha["stress"] = stress_metrics(rows, float(alpha.get("book_size") or 20_000_000.0), alpha.get("metrics") or {})
        available += int(alpha["stress"].get("available", False))
    return {"n_with_stress": available}


def build_stress_jobs(candidate: dict[str, Any], base_settings: dict[str, Any]) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    variants = [
        ("universe", {"universe": "TOP500"}),
        ("universe", {"universe": "TOP1000"}),
        ("universe", {"universe": "TOP3000"}),
        ("decay", {"decay": 0}),
        ("decay", {"decay": 8}),
        ("neutralization", {"neutralization": "MARKET"}),
        ("neutralization", {"neutralization": "INDUSTRY"}),
        ("neutralization", {"neutralization": "SUBINDUSTRY"}),
    ]
    for index, (kind, change) in enumerate(variants, 1):
        settings = {**base_settings, **change}
        jobs.append(
            {
                "job_id": f"{candidate.get('family', 'factor')}__stress_{kind}_{index:02d}",
                "kind": "stress",
                "expression": candidate["expression"],
                "settings": settings,
                "changes": change,
                "verification": candidate.get("verification") or {},
            }
        )
    return jobs
