from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_agent.brain.statistics import (
    annualized_sharpe,
    benjamini_hochberg,
    daily_returns_from_pnl,
    deflated_sharpe,
    pbo_cscv,
    two_sided_pvalue,
)


def test_daily_returns_from_cumulative_pnl():
    rows = [("2024-01-01", 0.0), ("2024-01-02", 1000.0), ("2024-01-03", 500.0)]
    returns = daily_returns_from_pnl(rows, 10_000.0)
    assert list(returns.round(6)) == [0.1, -0.05]
    assert len(returns) == 2


def test_deflated_sharpe_is_lower_with_more_trials():
    rng = np.random.default_rng(7)
    returns = pd.Series(rng.normal(0.0005, 0.01, 600))
    one = deflated_sharpe(returns, 1)
    many = deflated_sharpe(returns, 100)
    assert one["deflated_sharpe"] is not None
    assert many["deflated_sharpe"] is not None
    assert many["threshold_sharpe"] >= one["threshold_sharpe"]
    assert many["deflated_sharpe"] <= one["deflated_sharpe"]


def test_benjamini_hochberg_monotone_q_values():
    q = benjamini_hochberg({"a": 0.001, "b": 0.02, "c": 0.5, "d": None})
    assert q["a"] <= q["b"] <= q["c"]
    assert q["d"] is None


def test_pbo_returns_none_for_insufficient_candidates():
    matrix = pd.DataFrame({"a": np.random.default_rng(1).normal(size=100)})
    assert pbo_cscv(matrix)["pbo"] is None


def test_pbo_detects_best_train_candidate_underperforming_test():
    rng = np.random.default_rng(3)
    dates = pd.date_range("2020-01-01", periods=120)
    matrix = pd.DataFrame(
        {
            "stable": rng.normal(0.001, 0.01, 120),
            "fluke": np.concatenate([rng.normal(0.004, 0.01, 60), rng.normal(-0.004, 0.01, 60)]),
        },
        index=dates,
    )
    report = pbo_cscv(matrix, n_blocks=6, max_combinations=20)
    assert report["pbo"] is not None
    assert 0.0 <= report["pbo"] <= 1.0


def test_statistics_helpers():
    returns = pd.Series([0.01, -0.01, 0.02, 0.0, 0.01])
    assert annualized_sharpe(returns) is not None
    assert two_sided_pvalue(0.0) == 1.0
