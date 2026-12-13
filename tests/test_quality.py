from __future__ import annotations

import pandas as pd

from alpha_agent.data.quality import price_coverage_report


def test_price_coverage_report(tmp_path) -> None:
    intervals = pd.DataFrame(
        {
            "ticker": ["A", "B"],
            "valid_from": pd.to_datetime(["2020-01-01", "2020-01-03"]),
            "valid_to": pd.to_datetime(["2020-01-03", None]),
        }
    )
    panel = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
            "ticker": ["A", "A", "B"],
            "adjclose": [100.0, 101.0, 50.0],
        }
    )
    report = price_coverage_report(intervals, panel, tmp_path)
    assert report["weighted_coverage"] == 1.0
    assert report["missing_intervals"] == 0
    assert (tmp_path / "price_interval_coverage.csv").exists()
