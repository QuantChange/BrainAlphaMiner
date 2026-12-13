from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from alpha_agent.config import PATHS

BRAIN_ROOT = PATHS.artifacts / "brain"
CACHE_PATH = BRAIN_ROOT / "simulation_cache.json"


def canonical_expression(expression: str) -> str:
    text = str(expression or "").strip()
    output: list[str] = []
    quote: str | None = None
    for char in text:
        if quote:
            output.append(char)
            if char == quote:
                quote = None
            continue
        if char in "'\"":
            quote = char
            output.append(char)
        elif not char.isspace():
            output.append(char)
    return "".join(output)


def expression_hash(expression: str) -> str:
    return hashlib.sha256(canonical_expression(expression).encode("utf-8")).hexdigest()[:16]


def canonical_settings(settings: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(settings, dict):
        return {}
    return {str(key): settings[key] for key in sorted(settings)}


def settings_hash(settings: dict[str, Any] | None) -> str:
    payload = json.dumps(canonical_settings(settings), ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def trial_key(expression: str, settings: dict[str, Any] | None) -> str:
    return f"{expression_hash(expression)}:{settings_hash(settings)}"


def load_cache(path: Path = CACHE_PATH) -> dict[str, Any]:
    if not path.exists():
        return {"updated_at": None, "entries": {}}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return {"updated_at": None, "entries": {}}
    payload.setdefault("entries", {})
    return payload


def save_cache(payload: dict[str, Any], path: Path = CACHE_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload["updated_at"] = datetime.now().isoformat(timespec="seconds")
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def lookup(expression: str, settings: dict[str, Any] | None, path: Path = CACHE_PATH) -> dict[str, Any] | None:
    return load_cache(path).get("entries", {}).get(trial_key(expression, settings))


def put(
    expression: str,
    settings: dict[str, Any] | None,
    alpha_id: str,
    result: dict[str, Any] | None = None,
    path: Path = CACHE_PATH,
) -> dict[str, Any]:
    payload = load_cache(path)
    key = trial_key(expression, settings)
    entry = {
        "trial_key": key,
        "expression_hash": expression_hash(expression),
        "settings_hash": settings_hash(settings),
        "alpha_id": alpha_id,
        "expression": canonical_expression(expression),
        "settings": canonical_settings(settings),
        "result": result or {},
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    payload.setdefault("entries", {})[key] = entry
    save_cache(payload, path)
    return entry


def cache_summary(path: Path = CACHE_PATH) -> dict[str, Any]:
    payload = load_cache(path)
    entries = payload.get("entries", {})
    return {
        "entries": len(entries),
        "updated_at": payload.get("updated_at"),
        "alpha_ids": len({entry.get("alpha_id") for entry in entries.values()}),
    }


def populate_from_registry(registry: dict[str, Any], path: Path = CACHE_PATH) -> int:
    payload = load_cache(path)
    entries = payload.setdefault("entries", {})
    added = 0
    for alpha in registry.get("alphas", []):
        if not isinstance(alpha, dict) or not alpha.get("id"):
            continue
        expression = str(alpha.get("expression") or "")
        settings = alpha.get("settings") or {}
        key = trial_key(expression, settings)
        if key in entries:
            continue
        entries[key] = {
            "trial_key": key,
            "expression_hash": expression_hash(expression),
            "settings_hash": settings_hash(settings),
            "alpha_id": alpha["id"],
            "expression": canonical_expression(expression),
            "settings": canonical_settings(settings),
            "result": {
                "status": alpha.get("status"),
                "metrics": alpha.get("metrics") or {},
                "test_metrics": alpha.get("test_metrics") or {},
                "checks": alpha.get("checks") or [],
            },
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        added += 1
    save_cache(payload, path)
    return added
