from __future__ import annotations

from alpha_agent.brain.allocator import allocate, rank_candidates
from alpha_agent.brain.feedback import feedback_summary, record_feedback


def _registry():
    alphas = []
    for index, sharpe in enumerate([1.5, 0.2, 1.1, 0.4, 1.8, 0.1]):
        alphas.append(
            {
                "id": f"A{index}",
                "family": "quality" if index % 2 else "value",
                "expression": "ts_rank(operating_income / cap, 125)" if index % 2 else "rank(close)",
                "settings": {"universe": "TOP1000", "neutralization": "SUBINDUSTRY", "decay": 4},
                "metrics": {"sharpe": sharpe},
                "status": "UNSUBMITTED",
            }
        )
    return {"alphas": alphas}


def test_allocator_ranks_and_allocates():
    candidates = [
        {"id": "C1", "family": "quality", "expression": "ts_rank(operating_income / cap, 180)"},
        {"id": "C2", "family": "new_family", "expression": "rank(close)"},
    ]
    ranked = rank_candidates(candidates, _registry(), settings={"universe": "TOP1000", "decay": 4})
    assert len(ranked) == 2
    assert ranked[0]["allocator"]["rank"] == 1
    assert ranked[0]["allocator"]["ucb_score"] >= ranked[1]["allocator"]["ucb_score"]
    assert len(allocate(candidates, _registry(), 1)) == 1


def test_feedback_records_and_bias(tmp_path):
    path = tmp_path / "feedback.jsonl"
    record_feedback("A1", "approve", "good", expression="rank(close)", path=path)
    record_feedback("A1", "reject", "bad", expression="rank(close)", path=path)
    assert feedback_summary(path)["records"] == 2
    ranked = rank_candidates(
        [{"id": "A1", "family": "value", "expression": "rank(close)"}],
        _registry(),
        feedback_path=path,
    )
    assert ranked[0]["allocator"]["features"]["feedback_bias"] < 0
