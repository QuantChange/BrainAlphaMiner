from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from alpha_agent.brain.hashing import BRAIN_ROOT

FEEDBACK_PATH = BRAIN_ROOT / "feedback.jsonl"
DECISIONS = {"approve", "reject", "hold"}


def record_feedback(
    alpha_id: str,
    decision: str,
    reason: str = "",
    tags: list[str] | None = None,
    expression: str = "",
    path: Path = FEEDBACK_PATH,
) -> dict[str, Any]:
    decision = str(decision).lower()
    if decision not in DECISIONS:
        raise ValueError(f"decision must be one of {sorted(DECISIONS)}")
    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "alpha_id": str(alpha_id),
        "expression": str(expression),
        "decision": decision,
        "reason": str(reason),
        "tags": [str(tag) for tag in (tags or [])],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def load_feedback(path: Path | None = FEEDBACK_PATH) -> list[dict[str, Any]]:
    path = path or FEEDBACK_PATH
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def feedback_summary(path: Path | None = FEEDBACK_PATH) -> dict[str, Any]:
    records = load_feedback(path)
    decisions: dict[str, int] = {}
    for record in records:
        decision = str(record.get("decision") or "unknown")
        decisions[decision] = decisions.get(decision, 0) + 1
    return {"records": len(records), "decisions": decisions, "updated_at": records[-1].get("timestamp") if records else None}


def feedback_bias(alpha_id: str, expression: str = "", path: Path = FEEDBACK_PATH) -> float:
    bias = 0.0
    for record in load_feedback(path):
        same_alpha = str(record.get("alpha_id")) == str(alpha_id)
        same_expression = expression and str(record.get("expression") or "") == expression
        if not (same_alpha or same_expression):
            continue
        decision = str(record.get("decision"))
        bias += {"approve": 0.15, "reject": -0.30, "hold": -0.05}.get(decision, 0.0)
    return float(max(-1.0, min(1.0, bias)))
