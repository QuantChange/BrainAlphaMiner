from __future__ import annotations

from alpha_agent.brain.ledger import ledger_summary, load_ledger, record_trial


def test_ledger_records_and_deduplicates(tmp_path):
    path = tmp_path / "ledger.jsonl"
    settings = {"universe": "TOP1000"}
    first = record_trial(
        "rank(close)",
        settings,
        search_budget_id="batch1",
        source="browser_session",
        alpha_id="A1",
        status="UNSUBMITTED",
        metrics={"sharpe": 1.2},
        failure_codes=["OOS_DECAY"],
        path=path,
    )
    second = record_trial(
        "rank(close)",
        settings,
        search_budget_id="batch1",
        source="browser_session",
        alpha_id="A1",
        status="UNSUBMITTED",
        path=path,
    )
    assert first["trial_id"] == second["trial_id"]
    assert len(load_ledger(path)) == 1
    summary = ledger_summary(path)
    assert summary["records"] == 1
    assert summary["unique_trials"] == 1
    assert summary["failure_codes"]["OOS_DECAY"] == 1
