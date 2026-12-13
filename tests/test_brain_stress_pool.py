from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_agent.brain.pool import pool_metrics
from alpha_agent.brain.stress import stress_metrics


def test_stress_metrics_cost_and_regime():
    rows = []
    cumulative = 0.0
    rng = np.random.default_rng(5)
    for index, value in enumerate(rng.normal(1000.0, 20_000.0, 200)):
        cumulative += value
        rows.append((pd.Timestamp("2020-01-01") + pd.Timedelta(days=index), cumulative))
    result = stress_metrics([(str(date)[:10], value) for date, value in rows], 20_000_000.0, {"turnover": 0.2, "margin": 0.001})
    assert result["available"] is True
    assert "5bps" in result["cost_stress"]
    assert result["regime_proxy"]["high_vol_days"] > 0
    assert result["capacity"]["estimable"] is False
    assert result["capacity"]["break_even_cost_bps"] == 10.0


def test_pool_metrics_residual_and_marginal():
    index = pd.date_range("2020-01-01", periods=200)
    rng = np.random.default_rng(2)
    active_a = pd.Series(rng.normal(0.0005, 0.01, 200), index=index)
    active_b = pd.Series(rng.normal(0.0003, 0.01, 200), index=index)
    candidate = 0.6 * active_a + pd.Series(rng.normal(0.0002, 0.006, 200), index=index)
    matrix = pd.DataFrame({"A": active_a, "B": active_b})
    result = pool_metrics(candidate, matrix)
    assert result["available"] is True
    assert result["max_abs_corr"] is not None
    assert result["residual_sharpe"] is not None
    assert result["marginal_sharpe"] is not None
    assert set(result["corr_to_active"]) == {"A", "B"}
