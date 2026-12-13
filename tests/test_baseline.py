from __future__ import annotations

import pandas as pd

from alpha_agent.backtest.baseline import equal_weight_baseline
from alpha_agent.evaluation.metrics import max_drawdown, performance_metrics


def test_equal_weight_baseline_runs_with_dynamic_membership() -> None:
    dates = pd.bdate_range("2020-01-01", "2020-03-31")
    records = []
    for index, date in enumerate(dates):
        records.append({"date": date, "ticker": "A", "adjclose": 100.0 + index})
        records.append({"date": date, "ticker": "B", "adjclose": 50.0 + index * 0.5})
    panel = pd.DataFrame(records)
    intervals = pd.DataFrame(
        {
            "ticker": ["A", "B"],
            "valid_from": pd.to_datetime(["2020-01-01", "2020-02-01"]),
            "valid_to": pd.to_datetime(["2020-02-01", None]),
        }
    )

    result, metrics = equal_weight_baseline(panel, intervals, "2020-01-01", "2020-03-31", cost_bps=10)
    assert not result.empty
    assert result["nav"].iloc[-1] > 1.0
    assert result.loc["2020-01-31", "n_holdings"] == 1
    assert result.loc["2020-02-28", "n_holdings"] == 1
    assert metrics["total_cost"] >= 0.0


def test_delisting_assumption_is_applied_to_exited_missing_prices() -> None:
    dates = pd.bdate_range("2020-01-01", "2020-01-10")
    records = []
    for index, date in enumerate(dates):
        records.append({"date": date, "ticker": "B", "adjclose": 50.0 + index})
        if date <= pd.Timestamp("2020-01-03"):
            records.append({"date": date, "ticker": "A", "adjclose": 100.0 + index})
    panel = pd.DataFrame(records)
    intervals = pd.DataFrame(
        {
            "ticker": ["A", "B"],
            "valid_from": pd.to_datetime(["2020-01-01", "2020-01-01"]),
            "valid_to": pd.to_datetime(["2020-01-04", None]),
        }
    )
    _, metrics = equal_weight_baseline(
        panel,
        intervals,
        "2020-01-01",
        "2020-01-10",
        cost_bps=0,
        delisting_assumption=-1.0,
    )
    assert metrics["delisting_events"] >= 1
    assert metrics["delisting_return_applied"] < 0


def test_metrics_handle_drawdown() -> None:
    nav = pd.Series([1.0, 1.2, 0.9, 1.1])
    assert max_drawdown(nav) < 0.0
    metrics = performance_metrics(nav)
    assert metrics["cumulative_return"] > 0.0
    assert metrics["max_drawdown"] < 0.0
