from __future__ import annotations

import json

import pandas as pd

from alpha_agent.agents.deepseek import DeepSeekUsage
from alpha_agent.agents.timing_agent import run_timing_agent


class FakeClient:
    def chat(self, messages, temperature=0.7, max_tokens=2000, json_mode=True, thinking=False):  # noqa: A002
        content = json.dumps(
            {
                "candidates": [
                    {
                        "hypothesis": "High volatility reduces factor persistence.",
                        "expression": "zscore(vix, 20)",
                        "family": "volatility_regime",
                        "rationale": "Uses rolling VIX z-score as a risk-state signal.",
                    }
                ]
            }
        )
        return content, DeepSeekUsage(1000, 500, 0.001, 0.0072, 0.0072)


def test_timing_agent_mock_loop(tmp_path) -> None:
    dates = pd.bdate_range("2019-01-01", "2020-12-31")
    state = pd.DataFrame(
        {
            "vix": [20 + (index % 30) * 0.2 for index in range(len(dates))],
            "factor_ic_20": [0.01 + (index % 20) * 0.0001 for index in range(len(dates))],
            "factor_ls_return": [0.001 * ((index % 7) - 3) for index in range(len(dates))],
        },
        index=dates,
    )
    evaluation, summary = run_timing_agent(
        FakeClient(),
        state,
        tmp_path,
        n_candidates=1,
        train_end="2019-12-31",
        valid_start="2020-01-01",
        valid_end="2020-12-31",
    )
    assert summary["n_candidates"] == 1
    assert len(evaluation) == 1
    assert (tmp_path / "evaluation.csv").exists()
    assert (tmp_path / "run_summary.json").exists()
