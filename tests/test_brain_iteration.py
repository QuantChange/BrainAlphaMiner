from __future__ import annotations

from alpha_agent.brain.iteration import write_iteration_plan


def test_write_iteration_plan(tmp_path):
    path = write_iteration_plan(
        [{"family": "test", "expression": "rank(close)", "allocator": {"ucb_score": 1.0}}],
        {"failure_counts": {"LOW_FITNESS": 1}},
        tmp_path / "plan.json",
    )
    payload = __import__("json").loads(path.read_text(encoding="utf-8"))
    assert payload["candidates"][0]["family"] == "test"
    assert payload["failure_memory"]["failure_counts"]["LOW_FITNESS"] == 1
    assert "BRAIN base" in payload["next_step"]
