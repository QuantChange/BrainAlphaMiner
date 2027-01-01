from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests


class BudgetExceeded(RuntimeError):
    pass


# The model's own ceiling, from GET /models. Anything smaller is a limit we
# chose, and a reasoning call that reaches it truncates its JSON mid-string.
MODEL_MAX_OUTPUT_TOKENS = 393216
# The pre-call budget check cannot assume the ceiling will be spent: at the
# ceiling one call would look like 3.4 RMB and freeze the loop after a handful
# of calls. It prices a realistic completion instead, and the post-call hard
# stop remains the real protection.
EXPECTED_OUTPUT_TOKENS = 16384
REQUEST_TIMEOUT_SECONDS = 1800


@dataclass(frozen=True)
class DeepSeekUsage:
    input_tokens: int
    output_tokens: int
    cost_usd: float
    cost_rmb: float
    total_rmb: float


class DeepSeekClient:
    def __init__(
        self,
        api_key: str | None = None,
        model: str = "deepseek-flash",
        base_url: str = "https://api.deepseek.com",
        budget_rmb: float = 20.0,
        hard_stop_rmb: float = 18.0,
        rmb_per_usd: float = 7.2,
        input_usd_per_million: float = 0.30,
        output_usd_per_million: float = 1.20,
        log_path: Path | None = None,
        session: requests.Session | None = None,
        initial_spent_rmb: float = 0.0,
    ) -> None:
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        if not self.api_key:
            raise ValueError("DEEPSEEK_API_KEY is required")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.budget_rmb = budget_rmb
        self.hard_stop_rmb = hard_stop_rmb
        self.rmb_per_usd = rmb_per_usd
        self.input_usd_per_million = input_usd_per_million
        self.output_usd_per_million = output_usd_per_million
        self.log_path = log_path
        self.session = session or requests.Session()
        self.spent_rmb = float(initial_spent_rmb)

    @staticmethod
    def estimate_tokens(text: str) -> int:
        return max(1, len(text) // 4)

    def _estimated_call_rmb(
        self, messages: list[dict[str, str]], expected_output_tokens: int
    ) -> float:
        input_tokens = sum(self.estimate_tokens(message.get("content", "")) for message in messages)
        cost_usd = input_tokens * self.input_usd_per_million / 1_000_000
        cost_usd += expected_output_tokens * self.output_usd_per_million / 1_000_000
        return cost_usd * self.rmb_per_usd

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int | None = None,
        json_mode: bool = True,
        thinking: bool = False,
        reasoning_effort: str | None = None,
        expected_output_tokens: int = EXPECTED_OUTPUT_TOKENS,
    ) -> tuple[str, DeepSeekUsage]:
        estimated = self._estimated_call_rmb(messages, expected_output_tokens)
        if self.spent_rmb + estimated > self.hard_stop_rmb:
            raise BudgetExceeded(
                f"Estimated call cost {estimated:.4f} RMB would exceed hard stop "
                f"{self.hard_stop_rmb:.2f} RMB (spent {self.spent_rmb:.4f})"
            )

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens or MODEL_MAX_OUTPUT_TOKENS,
            "thinking": {"type": "enabled" if thinking else "disabled"},
        }
        if thinking and reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        response = self.session.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload_out = response.json()
        content = payload_out["choices"][0]["message"]["content"]
        usage = payload_out.get("usage", {})
        input_tokens = int(usage.get("prompt_tokens", self.estimate_tokens(" ".join(m["content"] for m in messages))))
        output_tokens = int(usage.get("completion_tokens", self.estimate_tokens(content)))
        cost_usd = input_tokens * self.input_usd_per_million / 1_000_000
        cost_usd += output_tokens * self.output_usd_per_million / 1_000_000
        cost_rmb = cost_usd * self.rmb_per_usd
        self.spent_rmb += cost_rmb
        if self.spent_rmb > self.hard_stop_rmb:
            raise BudgetExceeded(f"Hard stop reached: {self.spent_rmb:.4f} RMB")

        usage_record = DeepSeekUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
            cost_rmb=cost_rmb,
            total_rmb=self.spent_rmb,
        )
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "model": self.model,
                **usage_record.__dict__,
            }
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return content, usage_record


def total_spent_rmb(log_path: Path) -> float:
    """Sum the cost recorded in a DeepSeek usage log."""
    if not log_path.exists():
        return 0.0
    total = 0.0
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            total += float(json.loads(line).get("cost_rmb", 0.0))
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return total
