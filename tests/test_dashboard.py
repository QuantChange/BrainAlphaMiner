from __future__ import annotations

import pandas as pd

from alpha_agent.dashboard import generate_dashboard
from alpha_agent.factors.alpha191 import alpha191_manifest


def test_generate_dashboard(tmp_path) -> None:
    dates = pd.bdate_range("2020-01-01", periods=30)
    result = pd.DataFrame(
        {"nav": [1 + index * 0.001 for index in range(30)], "exposure": [0.5 + 0.2 * (index % 2) for index in range(30)]},
        index=dates,
    )
    metrics = {"cumulative_return": 0.03, "sharpe": 1.0, "max_drawdown": -0.02, "average_turnover": 0.01, "total_cost": 0.001, "average_exposure": 0.6}
    state = pd.DataFrame({"vix": [20 + index * 0.1 for index in range(30)], "factor_ic_20": [0.01] * 30}, index=dates)
    details = pd.DataFrame(
        [
            {
                "family": "test_factor",
                "expression": "rank(delta(close, 5))",
                "hypothesis": "Momentum persists.",
                "valid_ic": 0.02,
                "valid_rank_ic": 0.018,
                "valid_ic_tstat": 3.1,
                "valid_ic_significant_99": True,
                "valid_quintile_q1": 0.0001,
                "valid_quintile_q2": 0.0002,
                "valid_quintile_q3": 0.0003,
                "valid_quintile_q4": 0.0004,
                "valid_quintile_q5": 0.0005,
                "valid_quintile_monotonic": True,
                "alpha191_max_corr": 0.4,
                "alpha191_top_name": "alpha191_014",
                "alpha191_top_family": "reversal",
                "adoption_status": "adopted",
                "rejection_reason": "",
            }
        ]
    )
    output = generate_dashboard(
        result,
        metrics,
        result,
        metrics,
        result,
        metrics,
        state,
        "rank(delta(close, 5))",
        ["zscore(vix, 20)"],
        {"price": {}, "sec": {}, "macro": {}},
        {"top_factors": []},
        tmp_path / "dashboard.html",
        factor_details=details,
        scheduler_state={"running": False, "mode": None, "quota": 3, "adopted_today": 0},
        alpha191_factors=alpha191_manifest(),
    )
    assert output.exists()
    html = output.read_text(encoding="utf-8")
    assert "Agent Alpha Research Dashboard" in html
    assert "自动挖掘控制台" in html
    assert "因子挖掘详情" in html
    assert "Alpha191 基准" in html
    assert "plotly" in html.lower()
