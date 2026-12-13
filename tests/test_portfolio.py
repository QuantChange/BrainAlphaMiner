from __future__ import annotations

import pandas as pd

from alpha_agent.backtest.portfolio import (
    always_long_factor_backtest,
    equal_weight_universe_backtest,
    unified_portfolio_backtest,
)
from alpha_agent.data.loader import ResearchData


def _data() -> ResearchData:
    dates = pd.bdate_range("2020-01-01", "2020-06-30")
    records = []
    for index, date in enumerate(dates):
        for ticker, base, slope in [("A", 100.0, 0.2), ("B", 50.0, 0.05), ("C", 20.0, 0.01)]:
            price = base + index * slope
            records.append(
                {
                    "date": date,
                    "ticker": ticker,
                    "open": price,
                    "high": price * 1.01,
                    "low": price * 0.99,
                    "close": price,
                    "adjclose": price,
                    "volume": 1000.0 + index,
                }
            )
    intervals = pd.DataFrame(
        {
            "ticker": ["A", "B", "C"],
            "valid_from": pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-01"]),
            "valid_to": pd.to_datetime([None, None, None]),
        }
    )
    state = pd.DataFrame(
        {"vix": [20 + (index % 10) * 0.5 for index in range(len(dates))]},
        index=dates,
    )
    return ResearchData(intervals, pd.DataFrame(), pd.DataFrame(records), macro_panel=state)


def test_unified_portfolio_backtest() -> None:
    data = _data()
    result, metrics = unified_portfolio_backtest(
        data,
        data.macro_panel,
        "rank(delta(close, 5))",
        ["zscore(vix, 20)"],
        "2020-01-01",
        "2020-06-30",
        top_k=2,
        cost_bps=10,
    )
    assert not result.empty
    assert result["exposure"].between(0, 1).all()
    assert metrics["total_cost"] >= 0
    assert metrics["average_exposure"] > 0


def test_always_long_and_universe_baselines() -> None:
    data = _data()
    always_long, _ = always_long_factor_backtest(data, "rank(delta(close, 5))", "2020-01-01", "2020-06-30", top_k=2)
    benchmark, _ = equal_weight_universe_backtest(data, "2020-01-01", "2020-06-30")
    assert not always_long.empty
    assert not benchmark.empty
    assert always_long["exposure"].eq(1.0).all()
