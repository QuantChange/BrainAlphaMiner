from __future__ import annotations

import pandas as pd
import pytest

from alpha_agent.factors.timing_dsl import evaluate_timing_expression, parse_timing_expression


def _fields() -> dict[str, pd.Series]:
    dates = pd.bdate_range("2020-01-01", periods=50)
    return {
        "vix": pd.Series([20 + i * 0.1 for i in range(50)], index=dates),
        "factor_ic_20": pd.Series([0.01 + i * 0.0001 for i in range(50)], index=dates),
    }


def test_timing_dsl_evaluation() -> None:
    expression = "zscore(vix, 20) + delta(factor_ic_20, 5)"
    parsed = parse_timing_expression(expression)
    assert parsed.fields == ("factor_ic_20", "vix")
    values = evaluate_timing_expression(expression, _fields())
    assert not values.dropna().empty


def test_timing_dsl_rejects_code() -> None:
    with pytest.raises(ValueError):
        parse_timing_expression("__import__('os').system('echo unsafe')")
