from __future__ import annotations

import pandas as pd
import pytest

from alpha_agent.factors.dsl import evaluate_factor, factor_summary, parse_factor


def _panels() -> dict[str, pd.DataFrame]:
    dates = pd.bdate_range("2020-01-01", periods=8)
    close = pd.DataFrame(
        {
            "A": [100, 101, 103, 102, 105, 107, 106, 110],
            "B": [50, 49, 48, 47, 46, 45, 44, 43],
            "C": [20, 21, 20, 22, 23, 22, 24, 25],
        },
        index=dates,
    )
    volume = pd.DataFrame(
        {
            "A": [1000, 1100, 1200, 900, 1300, 1400, 1100, 1500],
            "B": [2000, 1900, 1800, 2100, 1700, 1600, 1800, 1500],
            "C": [3000, 2900, 3100, 2800, 3200, 3000, 3300, 3100],
        },
        index=dates,
    )
    return {"close": close, "volume": volume}


def test_parse_and_evaluate_factor() -> None:
    expression = "rank(delta(close, 3))"
    parsed = parse_factor(expression)
    assert parsed.fields == ("close",)
    assert parsed.operators == ("delta", "rank")
    values = evaluate_factor(expression, _panels())
    assert not values.empty
    assert values.notna().any().any()
    summary = factor_summary(expression, values)
    assert summary["complexity"] > 0


def test_dsl_rejects_arbitrary_code() -> None:
    for expression in [
        "__import__('os').system('echo unsafe')",
        "close[0]",
        "lambda: close",
        "open + unknown",
    ]:
        with pytest.raises(ValueError):
            parse_factor(expression)
