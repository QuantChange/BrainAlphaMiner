from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_agent.factors.alpha191 import (
    ALPHA191_FACTORS,
    alpha191_correlations,
    build_alpha191_library,
)


def _synthetic_panels(days: int = 320, tickers: int = 120) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2020-01-01", periods=days)
    names = [f"S{index:03d}" for index in range(tickers)]
    shocks = rng.normal(0.0, 0.01, size=(days, tickers))
    close = 50.0 * np.exp(np.cumsum(shocks, axis=0))
    open_ = close * (1.0 + rng.normal(0.0, 0.003, size=(days, tickers)))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.004, size=(days, tickers))))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.004, size=(days, tickers))))
    volume = rng.lognormal(mean=10.0, sigma=0.7, size=(days, tickers))
    return {
        "open": pd.DataFrame(open_, index=dates, columns=names),
        "high": pd.DataFrame(high, index=dates, columns=names),
        "low": pd.DataFrame(low, index=dates, columns=names),
        "close": pd.DataFrame(close, index=dates, columns=names),
        "volume": pd.DataFrame(volume, index=dates, columns=names),
        "returns": pd.DataFrame(close, index=dates, columns=names).pct_change(fill_method=None),
    }


def test_alpha191_library_builds_and_detects_clone() -> None:
    panels = _synthetic_panels()
    start = panels["close"].index[150]
    end = panels["close"].index[-1]
    library = build_alpha191_library(panels, start, end, warmup_days=400, use_cache=False)
    assert len(ALPHA191_FACTORS) >= 45
    assert len(library.names) >= 40
    clone = panels["close"] - panels["close"].shift(5)
    result = alpha191_correlations(clone, library, min_days=20)
    assert result["max_abs_mean_corr"] > 0.99
    assert result["top_name"]
    assert result["n_factors"] >= 40


def test_alpha191_library_requires_computable_factors() -> None:
    dates = pd.bdate_range("2020-01-01", periods=30)
    tickers = ["A", "B", "C"]
    panels = {
        "close": pd.DataFrame(np.ones((30, 3)), index=dates, columns=tickers),
        "volume": pd.DataFrame(np.ones((30, 3)), index=dates, columns=tickers),
    }
    expressions = {
        f"bench_{index}": "open - delay(close, 5)" for index in range(5)
    }
    with pytest.raises(ValueError):
        build_alpha191_library(panels, dates[0], dates[-1], expressions=expressions, use_cache=False)
