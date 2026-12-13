from __future__ import annotations

import pandas as pd

from alpha_agent.data.prices import _parse_chart_payload, _to_yahoo_ticker


def test_yahoo_ticker_normalization() -> None:
    assert _to_yahoo_ticker("BRK.B") == "BRK-B"
    assert _to_yahoo_ticker("AAPL") == "AAPL"


def test_parse_chart_payload() -> None:
    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [1577836800, 1577923200],
                    "indicators": {
                        "quote": [
                            {
                                "open": [100.0, 101.0],
                                "high": [102.0, 103.0],
                                "low": [99.0, 100.0],
                                "close": [101.0, 102.0],
                                "volume": [1000, 1100],
                            }
                        ],
                        "adjclose": [{"adjclose": [100.5, 101.5]}],
                    },
                }
            ]
        }
    }
    frame = _parse_chart_payload(payload)
    assert len(frame) == 2
    assert frame["date"].iloc[0] == pd.Timestamp("2020-01-01")
    assert frame["adjclose"].iloc[-1] == 101.5
