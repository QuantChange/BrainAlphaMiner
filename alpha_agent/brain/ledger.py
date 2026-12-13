from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from alpha_agent.brain.hashing import BRAIN_ROOT, expression_hash, settings_hash, trial_key

LEDGER_PATH = BRAIN_ROOT / "search_ledger.jsonl"


def _trial_id(
    expression: str,
    settings: dict[str, Any] | None,
    search_budget_id: str,
    source: str,
    alpha_id: str | None = None,
) -> str:
    payload = "|".join(
        [
            str(search_budget_id or ""),
            str(source or ""),
            str(alpha_id or ""),
            trial_key(expression, settings),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def load_ledger(path: Path = LEDGER_PATH) -> list[dict[str, Any]]:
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


def record_trial(
    expression: str,
    settings: dict[str, Any] | None = None,
    search_budget_id: str = "default",
    source: str = "unknown",
    alpha_id: str | None = None,
    status: str = "UNKNOWN",
    metrics: dict[str, Any] | None = None,
    test_metrics: dict[str, Any] | None = None,
    parent_ids: list[str] | None = None,
    mutation: dict[str, Any] | None = None,
    prompt_hash: str | None = None,
    model: str | None = None,
    failure_codes: list[str] | None = None,
    cost_rmb: float | None = None,
    simulation_seconds: float | None = None,
    notes: str = "",
    path: Path = LEDGER_PATH,
) -> dict[str, Any]:
    record = {
        "trial_id": _trial_id(expression, settings, search_budget_id, source, alpha_id),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "search_budget_id": search_budget_id,
        "source": source,
        "alpha_id": alpha_id,
        "expression": expression,
        "expression_hash": expression_hash(expression),
        "settings_hash": settings_hash(settings),
        "trial_key": trial_key(expression, settings),
        "status": status,
        "metrics": metrics or {},
        "test_metrics": test_metrics or {},
        "parent_ids": parent_ids or [],
        "mutation": mutation or {},
        "prompt_hash": prompt_hash,
        "model": model,
        "failure_codes": failure_codes or [],
        "cost_rmb": cost_rmb,
        "simulation_seconds": simulation_seconds,
        "notes": notes,
    }
    existing = {item.get("trial_id") for item in load_ledger(path)}
    if record["trial_id"] in existing:
        return record
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def ledger_summary(path: Path = LEDGER_PATH) -> dict[str, Any]:
    records = load_ledger(path)
    unique_trials = {record.get("trial_key") for record in records if record.get("trial_key")}
    budgets: dict[str, int] = {}
    statuses: dict[str, int] = {}
    failures: dict[str, int] = {}
    for record in records:
        budget = str(record.get("search_budget_id") or "default")
        budgets[budget] = budgets.get(budget, 0) + 1
        status = str(record.get("status") or "UNKNOWN")
        statuses[status] = statuses.get(status, 0) + 1
        for code in record.get("failure_codes") or []:
            failures[str(code)] = failures.get(str(code), 0) + 1
    return {
        "records": len(records),
        "unique_trials": len(unique_trials),
        "duplicate_trials": max(0, len(records) - len(unique_trials)),
        "budgets": budgets,
        "statuses": statuses,
        "failure_codes": failures,
        "updated_at": records[-1].get("timestamp") if records else None,
    }


def budget_records(search_budget_id: str, path: Path = LEDGER_PATH) -> list[dict[str, Any]]:
    return [record for record in load_ledger(path) if record.get("search_budget_id") == search_budget_id]


def has_trial(expression: str, settings: dict[str, Any] | None, path: Path = LEDGER_PATH) -> bool:
    key = trial_key(expression, settings)
    return any(record.get("trial_key") == key for record in load_ledger(path))
