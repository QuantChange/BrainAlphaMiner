from __future__ import annotations

import json

from alpha_agent.brain.evidence import ClaimEvidenceGraph


class FakeClient:
    def chat(self, messages, **kwargs):
        text = messages[-1]["content"]
        if "Return 2 to 5 claims" in text:
            return json.dumps(
                {
                    "claims": [
                        {
                            "claim_id": "C1",
                            "claim": "Improving profitability predicts returns.",
                            "prediction": "Positive OOS Sharpe.",
                            "required_fields": ["operating_income"],
                        },
                        {
                            "claim_id": "C2",
                            "claim": "Enterprise value reduces leverage contamination.",
                            "prediction": "Stable across capital structures.",
                            "required_fields": ["enterprise_value"],
                        },
                    ]
                }
            ), None
        if "For every claim return" in text:
            return json.dumps(
                {
                    "claims": [
                        {
                            "claim_id": "C1",
                            "support_score": 0.7,
                            "contradiction_score": 0.1,
                            "confidence": 0.8,
                            "status": "supported",
                            "supporting_sources": [1],
                            "contradicting_sources": [],
                            "reason": "Academic support.",
                        },
                        {
                            "claim_id": "C2",
                            "support_score": 0.4,
                            "contradiction_score": 0.2,
                            "confidence": 0.5,
                            "status": "mixed",
                            "supporting_sources": [2],
                            "contradicting_sources": [],
                            "reason": "Indirect support.",
                        },
                    ]
                }
            ), None
        raise AssertionError(text[:80])


def _academic(query, per_page):
    return [{"title": "Academic equity factor evidence", "url": "https://www.nber.org/papers/w1", "abstract": "stock return evidence", "source_type": "academic"}]


def _web(query, per_page):
    return [{"title": "Broker equity factor research", "url": "https://www.msci.com/research", "snippet": "portfolio factor evidence", "source_type": "broker_research"}]


def test_claim_evidence_graph_builds_and_scores_claims():
    graph = ClaimEvidenceGraph(FakeClient(), academic_search_fn=_academic, web_search_fn=_web)
    result = graph.build(
        {
            "family": "profitability",
            "expression": "ts_rank(operating_income / enterprise_value, 125)",
            "hypothesis": "Profitability trend predicts returns.",
            "rationale": "Operating earnings trend.",
        }
    )
    assert len(result["claims"]) == 2
    assert result["evidence"]
    assert result["claim_support_mean"] > 0.5
    assert result["unresolved_claims"] == ["C2"]
    assert result["claim_gate_pass"] is True
    assert result["claims"][0]["status"] == "supported"
