from __future__ import annotations

import pandas as pd

from alpha_agent.data.quality import macro_coverage_report, sec_coverage_report


def test_sec_coverage_report(tmp_path) -> None:
    facts = pd.DataFrame(
        {
            "ticker": ["A", "A"],
            "concept": ["Revenues", "NetIncomeLoss"],
            "value": [100.0, 10.0],
            "available_at": pd.to_datetime(["2020-01-01", "2020-02-01"]),
            "form": ["10-K", "10-K"],
        }
    )
    report = sec_coverage_report(facts, tmp_path)
    assert report["n_tickers"] == 1
    assert report["n_concepts"] == 2


def test_macro_coverage_report(tmp_path) -> None:
    panel = pd.DataFrame(
        {"DGS2": [1.0, 1.1], "VIXCLS": [20.0, None]},
        index=pd.to_datetime(["2020-01-01", "2020-01-02"]),
    )
    report = macro_coverage_report(panel, tmp_path)
    assert report["n_series"] == 2
    assert report["overall_missing_ratio"] == 0.25
