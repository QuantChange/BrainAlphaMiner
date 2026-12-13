from __future__ import annotations

import pandas as pd

from alpha_agent.evaluation.factors import factor_metrics


def test_factor_metrics() -> None:
    factor = pd.DataFrame(
        {"A": [1.0, 2.0, 3.0], "B": [2.0, 4.0, 6.0], "C": [3.0, 1.0, 2.0]},
        index=pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
    )
    returns = pd.DataFrame(
        {"A": [0.1, 0.2, 0.3], "B": [0.2, 0.4, 0.6], "C": [0.3, 0.1, 0.2]},
        index=factor.index,
    )
    metrics = factor_metrics(factor, returns)
    assert metrics["n_days"] == 3
    assert metrics["ic"] > 0.9
    assert metrics["rank_ic"] > 0.9
