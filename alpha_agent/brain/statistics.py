from __future__ import annotations

import itertools
import math
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

from alpha_agent.brain.hashing import BRAIN_ROOT
from alpha_agent.brain.ledger import load_ledger
from alpha_agent.brain.store import load_pnl

EULER_GAMMA = 0.5772156649015329
EULER_NUMBER = math.e


def daily_returns_from_pnl(rows: list[tuple[str, float]], book_size: float) -> pd.Series:
    if len(rows) < 2 or book_size <= 0:
        return pd.Series(dtype=float)
    dates = [date for date, _ in rows]
    cumulative = np.asarray([value for _, value in rows], dtype=float)
    increments = np.diff(cumulative) / float(book_size)
    return pd.Series(increments, index=pd.to_datetime(dates[1:]))


def annualized_sharpe(returns: pd.Series, periods: int = 252) -> float | None:
    clean = pd.Series(returns).replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 3:
        return None
    std = float(clean.std(ddof=1))
    if std <= 0:
        return None
    return float(clean.mean() / std * math.sqrt(periods))


def t_statistic(returns: pd.Series) -> float | None:
    clean = pd.Series(returns).replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 3:
        return None
    std = float(clean.std(ddof=1))
    if std <= 0:
        return None
    return float(clean.mean() / std * math.sqrt(len(clean)))


def two_sided_pvalue(t_stat: float | None) -> float | None:
    if t_stat is None or not math.isfinite(t_stat):
        return None
    return float(math.erfc(abs(t_stat) / math.sqrt(2.0)))


def _moments(returns: pd.Series) -> tuple[float, float]:
    clean = pd.Series(returns).replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 4:
        return 0.0, 3.0
    values = clean.to_numpy(dtype=float)
    mean = values.mean()
    std = values.std(ddof=1)
    if std <= 0:
        return 0.0, 3.0
    centered = (values - mean) / std
    skew = float(np.mean(centered**3))
    kurtosis = float(np.mean(centered**4))
    return skew, kurtosis


def expected_max_sharpe(n_trials: int, std_sharpe: float) -> float:
    if n_trials <= 1:
        return 0.0
    normal = NormalDist()
    first = normal.inv_cdf(1.0 - 1.0 / n_trials)
    second = normal.inv_cdf(1.0 - 1.0 / (n_trials * EULER_NUMBER))
    return float(std_sharpe * ((1.0 - EULER_GAMMA) * first + EULER_GAMMA * second))


def deflated_sharpe(returns: pd.Series, n_trials: int, periods: int = 252) -> dict[str, float | None]:
    clean = pd.Series(returns).replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 10:
        return {"observed_sharpe": None, "deflated_sharpe": None, "z_score": None, "threshold_sharpe": None}
    observed_annual = annualized_sharpe(clean, periods=periods)
    if observed_annual is None:
        return {"observed_sharpe": None, "deflated_sharpe": None, "z_score": None, "threshold_sharpe": None}
    observed = observed_annual / math.sqrt(periods)
    std_sharpe = math.sqrt((1.0 + 0.5 * observed**2) / len(clean))
    threshold = expected_max_sharpe(max(1, int(n_trials)), std_sharpe)
    skew, kurtosis = _moments(clean)
    denominator = math.sqrt(max(1e-12, 1.0 - skew * observed + (kurtosis - 1.0) / 4.0 * observed**2))
    z_score = (observed - threshold) * math.sqrt(len(clean) - 1.0) / denominator
    return {
        "observed_sharpe": float(observed_annual),
        "deflated_sharpe": float(NormalDist().cdf(z_score)),
        "z_score": float(z_score),
        "threshold_sharpe": float(threshold * math.sqrt(periods)),
        "skew": float(skew),
        "kurtosis": float(kurtosis),
        "n_obs": int(len(clean)),
        "n_trials": int(max(1, n_trials)),
    }


def benjamini_hochberg(p_values: dict[str, float | None]) -> dict[str, float | None]:
    valid = [(key, value) for key, value in p_values.items() if value is not None and math.isfinite(value)]
    result: dict[str, float | None] = {key: None for key in p_values}
    if not valid:
        return result
    ordered = sorted(valid, key=lambda item: item[1])
    m = len(ordered)
    running = 1.0
    q_values = [0.0] * m
    for index in range(m - 1, -1, -1):
        rank = index + 1
        q = min(running, ordered[index][1] * m / rank)
        running = q
        q_values[index] = min(1.0, q)
    for (key, _), q in zip(ordered, q_values):
        result[key] = float(q)
    return result


def pbo_cscv(
    return_matrix: pd.DataFrame,
    n_blocks: int = 6,
    max_combinations: int = 20,
) -> dict[str, float | int | None]:
    matrix = return_matrix.replace([np.inf, -np.inf], np.nan).dropna(axis=0, how="any")
    if matrix.shape[1] < 2 or matrix.shape[0] < n_blocks * 5:
        return {"pbo": None, "n_combinations": 0, "n_candidates": int(matrix.shape[1])}
    blocks = np.array_split(np.arange(matrix.shape[0]), n_blocks)
    train_size = max(1, n_blocks // 2)
    combinations = list(itertools.combinations(range(n_blocks), train_size))[:max_combinations]
    if not combinations:
        return {"pbo": None, "n_combinations": 0, "n_candidates": int(matrix.shape[1])}
    below_median = 0
    for train_blocks in combinations:
        train_indices = np.concatenate([blocks[index] for index in train_blocks])
        test_indices = np.concatenate([blocks[index] for index in range(n_blocks) if index not in train_blocks])
        train = matrix.iloc[train_indices]
        test = matrix.iloc[test_indices]
        train_sharpe = train.mean() / train.std(ddof=1).replace(0, np.nan)
        test_sharpe = test.mean() / test.std(ddof=1).replace(0, np.nan)
        if train_sharpe.dropna().empty or test_sharpe.dropna().empty:
            continue
        selected = train_sharpe.idxmax()
        median = float(test_sharpe.median())
        if float(test_sharpe.get(selected, np.nan)) <= median:
            below_median += 1
    return {
        "pbo": float(below_median / len(combinations)),
        "n_combinations": len(combinations),
        "n_candidates": int(matrix.shape[1]),
    }


def _budget_trial_counts(path: Any = None) -> dict[str, int]:
    records = load_ledger(path) if path is not None else load_ledger()
    counts: dict[str, set[str]] = {}
    for record in records:
        budget = str(record.get("search_budget_id") or "default")
        key = str(record.get("trial_key") or record.get("trial_id") or "")
        counts.setdefault(budget, set()).add(key)
    return {budget: len(keys) for budget, keys in counts.items()}


def apply_statistics(
    registry: dict[str, Any],
    default_trials: int | None = None,
    pnl_root: Any = BRAIN_ROOT,
    ledger_path: Any = None,
) -> dict[str, Any]:
    budget_counts = _budget_trial_counts(ledger_path)
    global_trials = max(1, len({record.get("trial_key") for record in load_ledger(ledger_path)}))
    returns_by_id: dict[str, pd.Series] = {}
    for alpha in registry.get("alphas", []):
        if not isinstance(alpha, dict):
            continue
        pnl_path = alpha.get("pnl_path")
        if not pnl_path:
            alpha["statistics"] = {"available": False, "reason": "no PnL"}
            continue
        try:
            rows = load_pnl(str(pnl_path), root=pnl_root)
        except FileNotFoundError:
            alpha["statistics"] = {"available": False, "reason": "PnL file missing"}
            continue
        returns = daily_returns_from_pnl(rows, float(alpha.get("book_size") or 20_000_000.0))
        if returns.empty:
            alpha["statistics"] = {"available": False, "reason": "empty PnL"}
            continue
        returns_by_id[str(alpha["id"])] = returns
        budget = str(alpha.get("search_budget_id") or "default")
        n_trials = default_trials or budget_counts.get(budget, global_trials)
        t_stat = t_statistic(returns)
        alpha["statistics"] = {
            "available": True,
            "annualized_sharpe": annualized_sharpe(returns),
            "t_stat": t_stat,
            "p_value": two_sided_pvalue(t_stat),
            "n_obs": int(len(returns)),
            "deflated_sharpe": deflated_sharpe(returns, n_trials),
        }
    if returns_by_id:
        matrix = pd.DataFrame(returns_by_id).dropna(axis=0, how="any")
        pbo = pbo_cscv(matrix)
        p_values = {
            alpha_id: (registry_alpha.get("statistics") or {}).get("p_value")
            for alpha_id, registry_alpha in {
                str(alpha.get("id")): alpha for alpha in registry.get("alphas", []) if isinstance(alpha, dict)
            }.items()
        }
        q_values = benjamini_hochberg(p_values)
        for alpha in registry.get("alphas", []):
            if not isinstance(alpha, dict) or not alpha.get("statistics"):
                continue
            alpha_id = str(alpha.get("id"))
            alpha["statistics"]["q_value"] = q_values.get(alpha_id)
            alpha["statistics"]["fdr_pass_10pct"] = (
                q_values.get(alpha_id) is not None and float(q_values[alpha_id]) <= 0.10
            )
            alpha["statistics"]["pbo"] = pbo
    return {
        "n_with_statistics": len(returns_by_id),
        "pbo": pbo if returns_by_id else None,
        "budget_trial_counts": budget_counts,
    }
