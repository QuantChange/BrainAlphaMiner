from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_agent.evaluation.factors import ic_significance, quintile_returns


def test_ic_significance_detects_strong_and_weak_signals() -> None:
    rng = np.random.default_rng(3)
    strong = pd.Series(rng.normal(0.05, 0.05, 300))
    weak = pd.Series(rng.normal(0.001, 0.05, 300))
    strong_stats = ic_significance(strong)
    weak_stats = ic_significance(weak)
    assert strong_stats["ic_tstat"] > 2.575
    assert strong_stats["ic_significant_99"] is True
    assert weak_stats["ic_tstat"] < 2.575
    assert weak_stats["ic_significant_99"] is False


def test_quintile_returns_strict_monotonic_and_non_monotonic() -> None:
    dates = pd.bdate_range("2020-01-01", periods=80)
    tickers = [f"S{index:03d}" for index in range(100)]
    ranks = np.arange(100, dtype=float)
    factor = pd.DataFrame(np.tile(ranks, (len(dates), 1)), index=dates, columns=tickers)

    monotonic_returns = pd.DataFrame(
        np.tile(ranks * 0.0001, (len(dates), 1)),
        index=dates,
        columns=tickers,
    )
    monotonic = quintile_returns(factor, monotonic_returns)
    assert monotonic["bucket_days"] == len(dates)
    assert monotonic["quintile_monotonic_up"] is True
    assert monotonic["quintile_spread"] > 0

    curved_returns = pd.DataFrame(
        np.tile((ranks - 50.0) ** 2 * 0.000001, (len(dates), 1)),
        index=dates,
        columns=tickers,
    )
    curved = quintile_returns(factor, curved_returns)
    assert curved["quintile_monotonic_up"] is False
