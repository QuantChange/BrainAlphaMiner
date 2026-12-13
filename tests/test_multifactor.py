from __future__ import annotations

import pandas as pd

from alpha_agent.backtest.multifactor import multifactor_portfolio_backtest
from alpha_agent.data.loader import ResearchData


def _data() -> ResearchData:
    dates = pd.bdate_range("2019-01-01", "2020-12-31")
    records = []
    for index, date in enumerate(dates):
        for ticker_index in range(60):
            price = 20.0 + ticker_index * 0.5 + index * (0.01 + ticker_index * 0.0001)
            records.append(
                {
                    "date": date,
                    "ticker": f"S{ticker_index}",
                    "open": price,
                    "high": price * 1.01,
                    "low": price * 0.99,
                    "close": price,
                    "adjclose": price,
                    "volume": 1000.0 + ticker_index,
                }
            )
    intervals = pd.DataFrame(
        {
            "ticker": [f"S{i}" for i in range(60)],
            "valid_from": pd.Timestamp("2019-01-01"),
            "valid_to": pd.NaT,
        }
    )
    state = pd.DataFrame({"vix": [20 + index * 0.01 for index in range(len(dates))]}, index=dates)
    return ResearchData(intervals, pd.DataFrame(), pd.DataFrame(records), macro_panel=state)


def test_composite_weights_and_backtest() -> None:
    data = _data()
    factors = [
        {"name": "f1", "expression": "rank(delta(close, 5))"},
        {"name": "f2", "expression": "rank(-1 * delta(close, 3))"},
    ]
    result, metrics, weights = multifactor_portfolio_backtest(
        data,
        data.macro_panel,
        factors,
        [],
        "2019-01-01",
        "2020-12-31",
        top_k=10,
        cost_bps=10,
        rebalance_frequency="M",
    )
    assert not result.empty
    assert abs(weights.sum(axis=1) - 1.0).max() < 1e-6
    assert weights.max().max() <= 0.500001
    assert metrics["total_cost"] >= 0
