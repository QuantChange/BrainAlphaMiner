from __future__ import annotations

import json

import pandas as pd

from alpha_agent.agents.deepseek import DeepSeekUsage
from alpha_agent.agents.evolution import FactorEvolutionSearch
from alpha_agent.data.loader import ResearchData


class MutationClient:
    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages, temperature=0.7, max_tokens=2000, json_mode=True, thinking=False):  # noqa: A002
        self.calls += 1
        window = 3 if self.calls == 1 else 2
        content = json.dumps(
            {
                "candidates": [
                    {
                        "hypothesis": "Shorter reversal window.",
                        "expression": f"rank(delta(close, {window}))",
                        "family": "reversal",
                        "rationale": "Mutates the window length.",
                    }
                ]
            }
        )
        return content, DeepSeekUsage(100, 100, 0.0001, 0.00072, 0.00072)


def test_evolution_search_mock(tmp_path) -> None:
    dates = pd.bdate_range("2019-01-01", "2020-12-31")
    tickers = [f"S{i}" for i in range(60)]
    records = []
    for index, date in enumerate(dates):
        for ticker_index, ticker in enumerate(tickers):
            price = 20.0 + ticker_index * 0.5 + index * (0.01 + ticker_index * 0.0001)
            records.append({"date": date, "ticker": ticker, "close": price, "adjclose": price, "volume": 1000.0 + ticker_index})
    data = ResearchData(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(records))
    search = FactorEvolutionSearch(MutationClient(), data, tmp_path, screen_alpha191=False)
    summary = search.run(
        [
            {
                "hypothesis": "Five-day reversal.",
                "expression": "rank(delta(close, 5))",
                "family": "reversal",
                "rationale": "Seed factor.",
            }
        ],
        iterations=2,
        candidates_per_expansion=1,
    )
    assert summary["n_nodes"] >= 2
    assert (tmp_path / "evolution_tree.json").exists()
    assert (tmp_path / "evolution_evaluation.csv").exists()
