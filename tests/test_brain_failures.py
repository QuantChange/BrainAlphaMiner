from __future__ import annotations

from alpha_agent.brain.failures import classify_alpha


def _alpha(**kwargs):
    base = {
        "id": "A1",
        "status": "UNSUBMITTED",
        "metrics": {"sharpe": 1.5, "fitness": 1.2},
        "test_metrics": {"sharpe": 0.4, "fitness": 0.1},
        "checks": [{"name": "LOW_SHARPE", "result": "PASS"}],
        "pnl_path": "pnl/A1.csv",
    }
    base.update(kwargs)
    return base


def test_classify_oos_decay_and_repairs():
    result = classify_alpha(_alpha())
    assert "OOS_DECAY" in result["failure_codes"]
    assert "shorten_lookback" in result["repair_actions"]
    assert result["failure_severity"] in {"warning", "blocking"}


def test_classify_check_failure_and_pending_self_correlation():
    result = classify_alpha(
        _alpha(
            checks=[
                {"name": "LOW_SHARPE", "result": "FAIL"},
                {"name": "SELF_CORRELATION", "result": "PENDING"},
            ]
        )
    )
    assert "LOW_SHARPE" in result["failure_codes"]
    assert "SELF_CORRELATION_PENDING" in result["failure_codes"]
    assert result["failure_severity"] == "blocking"


def test_classify_is_oos_divergence_and_missing_literature():
    result = classify_alpha(
        _alpha(
            metrics={"sharpe": 1.0, "fitness": 0.7},
            test_metrics={"sharpe": 1.4, "fitness": 1.1},
        )
    )
    assert "IS_OOS_DIVERGENCE" in result["failure_codes"]
    assert "LITERATURE_MISSING" in result["failure_codes"]
