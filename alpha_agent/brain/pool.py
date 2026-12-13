from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from alpha_agent.brain.statistics import annualized_sharpe, daily_returns_from_pnl
from alpha_agent.brain.store import load_pnl


def _returns_for(alpha: dict[str, Any], pnl_root: Any) -> pd.Series:
    if not alpha.get("pnl_path"):
        return pd.Series(dtype=float)
    try:
        rows = load_pnl(str(alpha["pnl_path"]), root=pnl_root)
    except FileNotFoundError:
        return pd.Series(dtype=float)
    return daily_returns_from_pnl(rows, float(alpha.get("book_size") or 20_000_000.0))


def active_return_matrix(registry: dict[str, Any], pnl_root: Any) -> pd.DataFrame:
    series: dict[str, pd.Series] = {}
    for alpha in registry.get("alphas", []):
        if not isinstance(alpha, dict) or str(alpha.get("status")) != "ACTIVE":
            continue
        returns = _returns_for(alpha, pnl_root)
        if not returns.empty:
            series[str(alpha["id"])] = returns
    if not series:
        return pd.DataFrame()
    return pd.DataFrame(series).dropna(axis=0, how="any")


def _pool_sharpe(frame: pd.DataFrame) -> float | None:
    if frame.empty:
        return None
    return annualized_sharpe(frame.mean(axis=1))


def pool_metrics(
    candidate_returns: pd.Series,
    active_matrix: pd.DataFrame,
    exclude_id: str | None = None,
) -> dict[str, Any]:
    if exclude_id and exclude_id in active_matrix.columns:
        active_matrix = active_matrix.drop(columns=[exclude_id])
    if candidate_returns.empty or active_matrix.empty:
        return {"available": False, "reason": "insufficient active/candidate PnL"}
    aligned = pd.concat([candidate_returns.rename("candidate"), active_matrix], axis=1).dropna(axis=0, how="any")
    if len(aligned) < 30:
        return {"available": False, "reason": "insufficient overlapping observations"}
    candidate = aligned["candidate"]
    active = aligned.drop(columns=["candidate"])
    correlations = active.apply(lambda column: candidate.corr(column))
    max_abs_corr = float(correlations.abs().max()) if not correlations.empty else None
    x = active.to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(x)), x])
    coefficients, *_ = np.linalg.lstsq(design, candidate.to_numpy(dtype=float), rcond=None)
    fitted = design @ coefficients
    residual = pd.Series(candidate.to_numpy(dtype=float) - fitted, index=aligned.index)
    total_variance = float(candidate.var(ddof=1))
    residual_variance = float(residual.var(ddof=1))
    r2 = 1.0 - residual_variance / total_variance if total_variance > 0 else None
    residual_std = math.sqrt(residual_variance) if residual_variance > 0 else None
    residual_sharpe = (
        float(coefficients[0] / residual_std * math.sqrt(252.0))
        if residual_std and residual_std > 0
        else None
    )
    without = _pool_sharpe(active)
    with_candidate = _pool_sharpe(pd.concat([active, candidate.rename("candidate")], axis=1))
    return {
        "available": True,
        "n_obs": int(len(aligned)),
        "corr_to_active": {str(key): float(value) for key, value in correlations.items() if value == value},
        "max_abs_corr": max_abs_corr,
        "residual_sharpe": residual_sharpe,
        "r2": r2,
        "pool_sharpe_without": without,
        "pool_sharpe_with": with_candidate,
        "marginal_sharpe": None if without is None or with_candidate is None else float(with_candidate - without),
        "intercept": float(coefficients[0]),
        "active_coefficients": {
            str(column): float(value) for column, value in zip(active.columns, coefficients[1:])
        },
    }


def apply_pool_metrics(registry: dict[str, Any], pnl_root: Any) -> dict[str, Any]:
    active = active_return_matrix(registry, pnl_root)
    available = 0
    for alpha in registry.get("alphas", []):
        if not isinstance(alpha, dict):
            continue
        returns = _returns_for(alpha, pnl_root)
        alpha["pool"] = pool_metrics(returns, active, exclude_id=str(alpha.get("id")))
        available += int(alpha["pool"].get("available", False))
    return {"n_with_pool_metrics": available, "n_active": int(active.shape[1])}
