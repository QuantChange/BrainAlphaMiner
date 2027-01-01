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


def test_chat_without_a_ceiling_sends_the_model_maximum() -> None:
    from alpha_agent.agents.deepseek import MODEL_MAX_OUTPUT_TOKENS

    session = FakeSession()
    client = DeepSeekClient(api_key="test", session=session)
    client.chat([{"role": "user", "content": "hello"}])
    assert session.payload["max_tokens"] == MODEL_MAX_OUTPUT_TOKENS


def test_reasoning_effort_is_forwarded() -> None:
    session = FakeSession()
    client = DeepSeekClient(api_key="test", session=session)
    client.chat(
        [{"role": "user", "content": "hello"}],
        thinking=True,
        reasoning_effort="max",
    )
    assert session.payload["thinking"] == {"type": "enabled"}
    assert session.payload["reasoning_effort"] == "max"
