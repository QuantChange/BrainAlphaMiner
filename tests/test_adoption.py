from __future__ import annotations

import pandas as pd

from alpha_agent.adoption import run_adoption_review
from alpha_agent.data.loader import ResearchData


class FakeLiterature:
    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores

    def review(self, candidate):
        score = self.scores[candidate["expression"]]
        return {
            "economic_score": score,
            "decision": "accept" if score >= 0.6 else "reject",
            "evidence_summary": "test",
            "supporting_papers": [1],
            "contradicting_papers": [],
        }


def fake_robustness(candidate, panels, train_end, valid_start, valid_end, oos_start, oos_end, **kwargs):
    passed = "good" in candidate["expression"]
    return {
        "passed": passed,
        "reasons": [] if passed else ["failed OOS"],
        "n_variants": 4,
        "positive_ic_ratio": 0.8,
        "positive_top50_sharpe_ratio": 0.8,
        "base_validation": {"valid_ic": 0.02, "valid_top50_sharpe": 1.0},
        "base_oos": {"oos_ic": 0.01, "oos_top50_sharpe": 0.8},
    }


def test_adoption_gate(tmp_path) -> None:
    data = ResearchData(
        pd.DataFrame(),
        pd.DataFrame(),
        pd.DataFrame({"date": [pd.Timestamp("2020-01-01")], "ticker": ["A"], "adjclose": [100.0]}),
    )
    candidates = [
        {"family": "a", "expression": "good", "hypothesis": "h", "rationale": "r"},
        {"family": "b", "expression": "bad", "hypothesis": "h", "rationale": "r"},
        {"family": "c", "expression": "lowlit", "hypothesis": "h", "rationale": "r"},
    ]
    review, summary = run_adoption_review(
        data,
        candidates,
        FakeLiterature({"good": 0.8, "bad": 0.8, "lowlit": 0.2}),
        tmp_path,
        robustness_fn=fake_robustness,
        screen_quant=False,
    )
    assert summary["n_adopted"] == 1
    assert summary["n_rejected_literature"] == 1
    assert summary["n_rejected_robustness"] == 1
    assert (tmp_path / "adoption_review.csv").exists()
