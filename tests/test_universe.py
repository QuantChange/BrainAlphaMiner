from __future__ import annotations

import pandas as pd

from alpha_agent.data.universe import (
    build_security_master,
    history_to_snapshots,
    snapshots_to_intervals,
    universe_as_of,
    validate_universe,
)


def test_dynamic_universe_intervals_and_as_of() -> None:
    history = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
            "tickers": ["A,B", "A,B", "B,C"],
        }
    )
    snapshots = history_to_snapshots(history)
    intervals = snapshots_to_intervals(history, snapshots)

    assert universe_as_of(intervals, "2020-01-01") == ["A", "B"]
    assert universe_as_of(intervals, "2020-01-02") == ["A", "B"]
    assert universe_as_of(intervals, "2020-01-03") == ["B", "C"]

    removed = intervals[(intervals["ticker"] == "A") & intervals["valid_to"].notna()].iloc[0]
    added = intervals[(intervals["ticker"] == "C") & intervals["valid_to"].isna()].iloc[0]
    assert removed["valid_to"] == pd.Timestamp("2020-01-03")
    assert added["valid_from"] == pd.Timestamp("2020-01-03")

    master = build_security_master(intervals, pd.Timestamp("2020-01-03"))
    assert set(master.loc[master["currently_active"], "ticker"]) == {"B", "C"}


def test_validate_universe_reports_early_warning() -> None:
    history = pd.DataFrame(
        {
            "date": pd.to_datetime(["1996-01-01", "1996-01-02"]),
            "tickers": ["A,B", "A,B"],
        }
    )
    snapshots = history_to_snapshots(history)
    intervals = snapshots_to_intervals(history, snapshots)
    report = validate_universe(history, snapshots, intervals)
    assert report["ok"] is True
    assert report["warnings"]
