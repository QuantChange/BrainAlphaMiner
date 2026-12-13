from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from alpha_agent.brain.hashing import BRAIN_ROOT

FIELD_CATALOG_PATH = BRAIN_ROOT / "field_catalog.json"
SEMANTIC_TERMS = {
    "value": {"book", "enterprise", "valuation", "earnings", "income", "eps", "cap"},
    "quality": {"profit", "margin", "quality", "cashflow", "cash", "accrual", "roe", "roa"},
    "analyst": {"estimate", "analyst", "revision", "recommendation", "forecast", "guidance", "anl4"},
    "sentiment": {"sentiment", "news", "social", "nws", "scl12"},
    "liquidity": {"volume", "adv", "turnover", "liquidity", "bid", "ask", "spread"},
    "volatility": {"volatility", "vol", "variance", "std", "risk"},
    "option": {"option", "implied", "call", "put", "skew"},
    "balance_sheet": {
        "asset",
        "debt",
        "equity",
        "equities",
        "liabil",
        "liabilities",
        "balance",
        "investment",
        "capex",
    },
}
# The data family comes from the catalog's own category rather than from term
# matching. Matching the word "price" in a description tagged 625 US News fields
# as price data; matching the dataset name tagged every field in "Price Volume
# Data for Equity" as balance_sheet via "Equity" and as value via "Price". Both
# made price-only alphas indistinguishable from fundamental value alphas in the
# structural fingerprint.
CATEGORY_TAGS = {
    "price volume": "price",
    "fundamental": "fundamental",
    "analyst": "analyst",
    "news": "news",
    "option": "option",
    "model": "model",
    "social media": "sentiment",
}
# Only these keys feed the term match; ``dataset`` and ``category`` are handled
# by CATEGORY_TAGS instead.
SEMANTIC_TEXT_KEYS = ("id", "description", "subcategory", "themes")


def _nested_name(value: Any) -> str:
    if isinstance(value, dict):
        return str(value.get("name") or value.get("id") or "")
    return str(value or "")


def semantic_tags(field: dict[str, Any]) -> list[str]:
    text = " ".join(
        str(field.get(key) or "")
        for key in SEMANTIC_TEXT_KEYS
    ).lower()
    tags = {
        tag
        for tag, terms in SEMANTIC_TERMS.items()
        if any(re.search(rf"\b{re.escape(term)}s?\b", text) for term in terms)
    }
    family = CATEGORY_TAGS.get(_nested_name(field.get("category")).strip().lower())
    if family:
        tags.add(family)
    return sorted(tags) or ["other"]


def normalize_field(field: dict[str, Any]) -> dict[str, Any]:
    normalized = {
        "id": str(field.get("id") or ""),
        "description": str(field.get("description") or ""),
        "type": str(field.get("type") or ""),
        "coverage": field.get("coverage"),
        "date_coverage": field.get("dateCoverage"),
        "alpha_count": field.get("alphaCount"),
        "user_count": field.get("userCount"),
        "delay": field.get("delay"),
        "region": field.get("region"),
        "universe": field.get("universe"),
        "dataset": _nested_name(field.get("dataset")),
        "category": _nested_name(field.get("category")),
        "subcategory": _nested_name(field.get("subcategory")),
        "themes": field.get("themes") or [],
    }
    normalized["semantic_tags"] = semantic_tags(normalized)
    normalized["usable_matrix"] = normalized["type"].upper() == "MATRIX"
    return normalized


def build_catalog(raw: dict[str, Any]) -> dict[str, Any]:
    results = raw.get("results", []) if isinstance(raw, dict) else []
    fields = [normalize_field(field) for field in results if isinstance(field, dict) and field.get("id")]
    fields.sort(key=lambda field: str(field["id"]))
    return {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "count": len(fields),
        "source_count": raw.get("count") if isinstance(raw, dict) else None,
        "fields": fields,
    }


def save_catalog(catalog: dict[str, Any], path: Path = FIELD_CATALOG_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def load_catalog(path: Path = FIELD_CATALOG_PATH) -> dict[str, Any]:
    if not path.exists():
        return {"count": 0, "fields": []}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {"count": 0, "fields": []}


def usable_fields(
    catalog: dict[str, Any] | None = None,
    min_coverage: float = 0.5,
    tags: list[str] | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    catalog = catalog or load_catalog()
    fields = [
        field
        for field in catalog.get("fields", [])
        if field.get("usable_matrix")
        and float(field.get("coverage") or 0) >= min_coverage
        and (not tags or any(tag in field.get("semantic_tags", []) for tag in tags))
    ]
    fields.sort(key=lambda field: (-float(field.get("coverage") or 0), -int(field.get("user_count") or 0), str(field["id"])))
    return fields[:limit]


def catalog_summary(catalog: dict[str, Any] | None = None) -> dict[str, Any]:
    catalog = catalog or load_catalog()
    fields = catalog.get("fields", [])
    tags: dict[str, int] = {}
    types: dict[str, int] = {}
    for field in fields:
        types[str(field.get("type"))] = types.get(str(field.get("type")), 0) + 1
        for tag in field.get("semantic_tags", []):
            tags[tag] = tags.get(tag, 0) + 1
    return {
        "count": len(fields),
        "types": types,
        "semantic_tags": dict(sorted(tags.items(), key=lambda item: -item[1])),
        "usable_matrix": sum(1 for field in fields if field.get("usable_matrix")),
    }


def field_prompt(catalog: dict[str, Any] | None = None, limit: int = 80) -> str:
    fields = usable_fields(catalog, min_coverage=0.5, limit=limit)
    lines = []
    for field in fields:
        lines.append(
            f"- {field['id']} | tags={','.join(field.get('semantic_tags', []))} | "
            f"coverage={field.get('coverage')} | dataset={field.get('dataset')}"
        )
    return "\n".join(lines)
