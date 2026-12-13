from __future__ import annotations

import pytest

from alpha_agent.agents.deepseek import BudgetExceeded, DeepSeekClient


class FakeResponse:
    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {
            "choices": [{"message": {"content": "{\"candidates\": []}"}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
        }


class FakeSession:
    def __init__(self) -> None:
        self.payload = None

    def post(self, url, headers, json, timeout):  # noqa: A002 - requests signature
        self.payload = json
        return FakeResponse()


def test_deepseek_usage_and_budget_logging(tmp_path) -> None:
    session = FakeSession()
    log_path = tmp_path / "usage.jsonl"
    client = DeepSeekClient(api_key="test", session=session, log_path=log_path)
    content, usage = client.chat([{"role": "user", "content": "hello"}], max_tokens=500)
    assert content == "{\"candidates\": []}"
    assert usage.input_tokens == 1000
    assert usage.output_tokens == 500
    assert usage.total_rmb > 0
    assert log_path.exists()
    assert session.payload["model"] == "deepseek-flash"


def test_deepseek_hard_stop() -> None:
    client = DeepSeekClient(api_key="test", session=FakeSession(), hard_stop_rmb=0.0001)
    with pytest.raises(BudgetExceeded):
        client.chat([{"role": "user", "content": "hello"}], max_tokens=500)
