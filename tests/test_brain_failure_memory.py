from __future__ import annotations

from alpha_agent.brain.failure_memory import build_failure_memory, memory_feedback


def _alpha(alpha_id, family, status="UNSUBMITTED", codes=None, pool=None, claims=None):
    return {
        "id": alpha_id,
        "family": family,
        "status": status,
        "expression": "rank(close)",
        "effective": status == "ACTIVE",
        "metrics": {"sharpe": 1.5 if status == "ACTIVE" else 0.2},
        "failure_codes": codes or [],
        "pool": pool or {"available": False},
        "claims": claims or {},
    }


def test_failure_memory_tracks_repairs_and_pool_redundancy():
    registry = {
        "alphas": [
            _alpha("A1", "good", "ACTIVE", pool={"available": True, "max_abs_corr": 0.4, "marginal_sharpe": 0.2}),
            _alpha("A2", "bad", codes=["LOW_FITNESS"], pool={"available": True, "max_abs_corr": 0.8, "marginal_sharpe": -0.1}),
            _alpha("A3", "bad", codes=["OOS_DECAY"], claims={"claim_gate_pass": False}),
        ]
    }
    memory = build_failure_memory(registry)
    assert memory["failure_counts"]["LOW_FITNESS"] == 1
    assert memory["failure_counts"]["POOL_REDUNDANT"] == 1
    assert memory["failure_counts"]["CLAIM_UNRESOLVED"] == 1
    assert "reduce_turnover" in memory["repair_actions"]
    assert "bad" in memory["avoid_families"]
    assert "good" in memory["promising_families"]
    assert "Failure memory" in memory_feedback(memory)
