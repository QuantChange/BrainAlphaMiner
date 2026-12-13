from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

IC_TSTAT_99 = 2.5758293035489004


def ic_significance(ic: pd.Series, confidence: float = 0.99) -> dict[str, float | bool]:
    clean = pd.Series(ic).replace([np.inf, -np.inf], np.nan).dropna()
    n_days = int(len(clean))
    if n_days < 2:
        return {
            "ic_tstat": 0.0,
            "ic_pvalue": 1.0,
            "ic_significant_99": False,
            "ic_std": 0.0,
        }
    std = float(clean.std(ddof=1))
    mean = float(clean.mean())
    tstat = mean / (std / np.sqrt(n_days)) if std > 0 else 0.0
    pvalue = 2.0 * (1.0 - NormalDist().cdf(abs(tstat)))
    critical = NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)
    return {
        "ic_tstat": float(tstat),
        "ic_pvalue": float(pvalue),
        "ic_significant_99": bool(abs(tstat) >= critical),
        "ic_std": std,
    }


def quintile_returns(
    factor_values: pd.DataFrame,
    forward_returns: pd.DataFrame,
    n_buckets: int = 5,
    min_names: int = 50,
    min_days: int = 20,
) -> dict[str, object]:
    aligned_factor, aligned_returns = factor_values.align(forward_returns, join="inner")
    bucket_daily: list[list[float]] = [[] for _ in range(n_buckets)]
    for date in aligned_factor.index:
        factor_row = aligned_factor.loc[date].dropna()
        return_row = aligned_returns.loc[date].dropna()
        common = factor_row.index.intersection(return_row.index)
        if len(common) < min_names:
            continue
        factor_row = factor_row.loc[common]
        return_row = return_row.loc[common]
        ranks = factor_row.rank(method="first")
        buckets = pd.qcut(ranks, n_buckets, labels=False, duplicates="drop")
        if buckets.nunique() < n_buckets:
            continue
        means = return_row.groupby(buckets).mean()
        for bucket in range(n_buckets):
            bucket_daily[bucket].append(float(means.get(bucket, np.nan)))

    days = min((len(values) for values in bucket_daily), default=0)
    if days < min_days:
        return {
            "bucket_returns": tuple(0.0 for _ in range(n_buckets)),
            "bucket_days": int(days),
            "quintile_monotonic_up": False,
            "quintile_monotonic_down": False,
            "quintile_spread": 0.0,
        }
    bucket_means = tuple(float(np.nanmean(values)) for values in bucket_daily)
    diffs = np.diff(bucket_means)
    return {
        "bucket_returns": bucket_means,
        "bucket_days": int(days),
        "quintile_monotonic_up": bool(np.all(diffs > 0)),
        "quintile_monotonic_down": bool(np.all(diffs < 0)),
        "quintile_spread": float(bucket_means[-1] - bucket_means[0]),
    }


def daily_cross_sectional_ic(
    factor_values: pd.DataFrame,
    forward_returns: pd.DataFrame,
    method: str = "pearson",
) -> pd.Series:
    if method not in {"pearson", "spearman"}:
        raise ValueError("method must be 'pearson' or 'spearman'")
    aligned = factor_values.align(forward_returns, join="inner")
    if aligned[0].empty:
        return pd.Series(dtype=float)
    if method == "spearman":
        return aligned[0].corrwith(aligned[1], method="spearman", axis=1)
    return aligned[0].corrwith(aligned[1], method="pearson", axis=1)


def factor_metrics(
    factor_values: pd.DataFrame,
    forward_returns: pd.DataFrame,
) -> dict[str, float]:
    ic = daily_cross_sectional_ic(factor_values, forward_returns, "pearson").dropna()
    rank_ic = daily_cross_sectional_ic(factor_values, forward_returns, "spearman").dropna()
    if ic.empty:
        return {
            "ic": 0.0,
            "icir": 0.0,
            "rank_ic": 0.0,
            "rank_icir": 0.0,
            "n_days": 0.0,
            "ic_tstat": 0.0,
            "ic_pvalue": 1.0,
            "ic_significant_99": False,
            "rank_ic_tstat": 0.0,
            "rank_ic_pvalue": 1.0,
            "rank_ic_significant_99": False,
        }
    ic_stats = ic_significance(ic)
    rank_stats = ic_significance(rank_ic)
    return {
        "ic": float(ic.mean()),
        "icir": float(ic.mean() / ic.std(ddof=1)) if ic.std(ddof=1) > 0 else 0.0,
        "rank_ic": float(rank_ic.mean()) if not rank_ic.empty else 0.0,
        "rank_icir": float(rank_ic.mean() / rank_ic.std(ddof=1)) if not rank_ic.empty and rank_ic.std(ddof=1) > 0 else 0.0,
        "n_days": float(len(ic)),
        "ic_tstat": float(ic_stats["ic_tstat"]),
        "ic_pvalue": float(ic_stats["ic_pvalue"]),
        "ic_significant_99": bool(ic_stats["ic_significant_99"]),
        "rank_ic_tstat": float(rank_stats["ic_tstat"]),
        "rank_ic_pvalue": float(rank_stats["ic_pvalue"]),
        "rank_ic_significant_99": bool(rank_stats["ic_significant_99"]),
    }
