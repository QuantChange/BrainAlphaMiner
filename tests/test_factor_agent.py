from __future__ import annotations

import json

import numpy as np
import pandas as pd

from alpha_agent.agents.deepseek import DeepSeekUsage
from alpha_agent.agents.factor_agent import run_factor_agent
from alpha_agent.data.loader import ResearchData


class FakeClient:
    def chat(self, messages, temperature=0.7, max_tokens=2000, json_mode=True, thinking=False):  # noqa: A002
        content = json.dumps(
            {
                "candidates": [
                    {
                        "hypothesis": "Recent relative price trends persist.",
                        "expression": "rank(delta(close, 5))",
                        "family": "momentum",
                        "rationale": "Ranks five-day price changes across stocks.",
                    }
                ]
            }
        )
        usage = DeepSeekUsage(1000, 500, 0.001, 0.0072, 0.0072)
        return content, usage


def test_factor_agent_mock_loop(tmp_path) -> None:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2019-01-01", "2020-12-31")
    tickers = [f"S{index}" for index in range(60)]
    signal = np.linspace(-1.0, 1.0, len(tickers))
    prices = {ticker: 100.0 for ticker in tickers}
    records = []
    for date in dates:
        for index, ticker in enumerate(tickers):
            daily_return = 0.0025 * signal[index] + rng.normal(0.0, 0.002)
            prices[ticker] *= 1.0 + daily_return
            records.append(
                {
                    "date": date,
                    "ticker": ticker,
                    "close": prices[ticker],
                    "adjclose": prices[ticker],
                    "volume": 1000.0 + index * 10.0,
                }
            )
    data = ResearchData(
        universe_intervals=pd.DataFrame(),
        security_master=pd.DataFrame(),
        price_panel=pd.DataFrame(records),
    )
    evaluation, summary = run_factor_agent(
        FakeClient(),
        data,
        tmp_path,
        n_candidates=1,
        train_end="2019-12-31",
        valid_start="2020-01-01",
        valid_end="2020-12-31",
        screen_alpha191=False,
    )
    assert summary["n_candidates"] == 1
    assert evaluation["status"].iloc[0] == "accepted"
    assert evaluation["valid_ic_tstat"].iloc[0] > 2.575
    assert bool(evaluation["valid_quintile_monotonic"].iloc[0])
    assert (tmp_path / "evaluation.csv").exists()
    assert (tmp_path / "run_summary.json").exists()
