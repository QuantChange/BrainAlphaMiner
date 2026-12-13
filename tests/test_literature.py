from __future__ import annotations

import json

from alpha_agent.agents.literature import LiteratureReviewAgent, reconstruct_abstract


class FakeClient:
    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages, temperature=0.7, max_tokens=2000, json_mode=True, thinking=False):  # noqa: A002
        self.calls += 1
        if self.calls == 1:
            return json.dumps({"queries": ["short term reversal", "stock reversal"]}), None
        return json.dumps(
            {
                "economic_score": 0.75,
                "mechanism_match": "Consistent with short-term reversal literature.",
                "supporting_papers": [1],
                "contradicting_papers": [],
                "evidence_summary": "Supported by reversal evidence.",
                "decision": "accept",
            }
        ), None


def fake_search(query: str, per_page: int) -> list[dict]:
    return [{"id": "W1", "doi": "10.1/x", "title": "Short-term reversal", "year": 2020, "abstract": "Evidence.", "cited_by_count": 10, "authors": [], "source": "Journal"}]


def test_reconstruct_abstract() -> None:
    assert reconstruct_abstract({"hello": [0], "world": [1]}) == "hello world"


def test_literature_review() -> None:
    agent = LiteratureReviewAgent(FakeClient(), search_fn=fake_search)
    result = agent.review(
        {
            "hypothesis": "Short-term reversal",
            "expression": "rank(-delta(close, 5))",
            "family": "reversal",
            "rationale": "Losers rebound.",
        }
    )
    assert result["economic_score"] == 0.75
    assert result["decision"] == "accept"
    assert len(result["evidence"]) == 1
