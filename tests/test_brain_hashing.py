from __future__ import annotations

from alpha_agent.brain.hashing import (
    expression_hash,
    lookup,
    populate_from_registry,
    put,
    settings_hash,
    trial_key,
)


def test_hashes_are_stable_and_whitespace_insensitive():
    first = expression_hash("rank( close )")
    second = expression_hash("rank(close)")
    assert first == second
    assert settings_hash({"universe": "TOP1000", "delay": 1}) == settings_hash(
        {"delay": 1, "universe": "TOP1000"}
    )
    assert trial_key("rank(close)", {"delay": 1}) != trial_key("rank(open)", {"delay": 1})


def test_simulation_cache_round_trip(tmp_path):
    path = tmp_path / "cache.json"
    settings = {"universe": "TOP1000", "delay": 1}
    put("rank(close)", settings, "A1", {"status": "UNSUBMITTED"}, path=path)
    entry = lookup("rank(close)", settings, path=path)
    assert entry is not None
    assert entry["alpha_id"] == "A1"
    assert lookup("rank(open)", settings, path=path) is None


def test_populate_cache_from_registry(tmp_path):
    path = tmp_path / "cache.json"
    registry = {
        "alphas": [
            {
                "id": "A1",
                "expression": "rank(close)",
                "settings": {"universe": "TOP1000"},
                "status": "UNSUBMITTED",
                "metrics": {"sharpe": 1.2},
                "test_metrics": {"sharpe": 0.4},
                "checks": [],
            }
        ]
    }
    assert populate_from_registry(registry, path=path) == 1
    assert populate_from_registry(registry, path=path) == 0
    assert lookup("rank(close)", {"universe": "TOP1000"}, path=path)["alpha_id"] == "A1"
