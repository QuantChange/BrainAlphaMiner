from __future__ import annotations

import json

from alpha_agent.brain.agent import propose_brain_candidates


class FakeUsage:
    prompt_tokens = 10
    completion_tokens = 20
    cost_rmb = 0.001


class FakeClient:
    def chat(self, messages, **kwargs):
        return json.dumps(
            {
                "candidates": [
                    {
                        "family": "quality trend",
                        "expression": "ts_rank(operating_income / sales, 125)",
                        "hypothesis": "Improving operating margins predict returns.",
                        "rationale": "Margin trend captures profitability improvement.",
                    },
                    {
                        "family": "bad local syntax",
                        "expression": "mean(close, 20)",
                        "hypothesis": "bad",
                        "rationale": "bad",
                    },
                ]
            }
        ), FakeUsage()


def test_propose_brain_candidates_filters_invalid_local_dsl(tmp_path):
    candidates, summary = propose_brain_candidates(FakeClient(), n_candidates=2, output_dir=tmp_path)
    assert len(candidates) == 1
    assert candidates[0]["family"] == "quality trend"
    assert "ts_rank(" in candidates[0]["expression"]
    assert summary["n_rejected"] == 1
    assert (tmp_path / "candidates.json").exists()
