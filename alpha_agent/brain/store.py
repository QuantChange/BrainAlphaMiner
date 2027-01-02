from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from alpha_agent.brain.hashing import expression_hash, settings_hash, trial_key
from alpha_agent.config import PATHS

BRAIN_ROOT = PATHS.artifacts / "brain"
PNL_DIR = BRAIN_ROOT / "pnl"
REGISTRY_PATH = BRAIN_ROOT / "registry.json"
DEFAULT_BOOK_SIZE = 20_000_000.0


def _as_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _normalize_pnl(payload: Any) -> list[tuple[str, float]]:
    if not isinstance(payload, dict):
        return []
    records = payload.get("records")
    if not isinstance(records, list):
        return []
    rows: list[tuple[str, float]] = []
    for record in records:
        if not isinstance(record, (list, tuple)) or len(record) < 2:
            continue
        value = _as_float(record[1])
        if value is None:
            continue
        rows.append((str(record[0])[:10], value))
    rows.sort(key=lambda item: item[0])
    return rows


def _write_pnl(alpha_id: str, rows: list[tuple[str, float]], root: Path = BRAIN_ROOT) -> str | None:
    if not rows:
        return None
    relative = Path("pnl") / f"{alpha_id}.csv"
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "pnl"])
        writer.writerows(rows)
    return relative.as_posix()


def _normalize_checks(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, list):
        return []
    checks: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        checks.append(
            {
                "name": str(item.get("name", "")),
                "result": str(item.get("result", "")).upper(),
                "value": _as_float(item.get("value")),
                "limit": _as_float(item.get("limit")),
            }
        )
    return checks


def normalize_alpha(
    alpha: dict[str, Any],
    pnl_payload: Any = None,
    pnl_root: Path | None = None,
) -> dict[str, Any]:
    alpha_id = str(alpha.get("id", "")).strip()
    if not alpha_id:
        raise ValueError("alpha payload is missing id")
    settings = alpha.get("settings") if isinstance(alpha.get("settings"), dict) else {}
    is_payload = alpha.get("is") if isinstance(alpha.get("is"), dict) else {}
    train_payload = alpha.get("train") if isinstance(alpha.get("train"), dict) else {}
    test_payload = alpha.get("test") if isinstance(alpha.get("test"), dict) else {}
    regular = alpha.get("regular")
    if isinstance(regular, dict):
        expression = str(regular.get("code", ""))
    elif isinstance(regular, str):
        expression = regular
    else:
        expression = str(alpha.get("code", ""))
    checks = _normalize_checks(is_payload.get("checks"))
    status = str(alpha.get("status") or ("ACTIVE" if alpha.get("dateSubmitted") else "UNSUBMITTED")).upper()
    checks_pass = bool(checks) and all(check["result"] == "PASS" for check in checks)
    checks_failed = any(check["result"] == "FAIL" for check in checks)
    checks_pending = any(check["result"] == "PENDING" for check in checks)
    candidate = bool(checks) and not checks_failed and not checks_pass
    effective = status in {"ACTIVE", "SUBMITTED"} or checks_pass
    book_size = _as_float(is_payload.get("bookSize")) or DEFAULT_BOOK_SIZE
    pnl_rows = _normalize_pnl(pnl_payload)
    pnl_path = _write_pnl(alpha_id, pnl_rows, root=pnl_root or BRAIN_ROOT)
    metric_keys = (
        "sharpe",
        "fitness",
        "turnover",
        "returns",
        "drawdown",
        "margin",
        "longCount",
        "shortCount",
        "bookSize",
        "startDate",
        "endDate",
    )
    metrics = {key: is_payload.get(key) for key in metric_keys if key in is_payload}
    train_metrics = {key: train_payload.get(key) for key in metric_keys if key in train_payload}
    test_metrics = {key: test_payload.get(key) for key in metric_keys if key in test_payload}
    return {
        "id": alpha_id,
        "name": alpha.get("name") or "",
        "family": alpha.get("family") or alpha.get("category") or "",
        "expression": expression,
        "expression_hash": expression_hash(expression),
        "settings_hash": settings_hash(settings),
        "trial_key": trial_key(expression, settings),
        "category": alpha.get("category"),
        "tags": alpha.get("tags") or [],
        "status": status,
        "grade": alpha.get("grade"),
        "date_created": alpha.get("dateCreated"),
        "date_modified": alpha.get("dateModified"),
        "date_submitted": alpha.get("dateSubmitted"),
        "settings": settings,
        "metrics": metrics,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "parent_ids": alpha.get("parent_ids") or [],
        "mutation": alpha.get("mutation") or {},
        "search_budget_id": alpha.get("search_budget_id"),
        "prompt_hash": alpha.get("prompt_hash"),
        "model": alpha.get("model"),
        "literature": alpha.get("literature") if isinstance(alpha.get("literature"), dict) else None,
        "claims": alpha.get("claims") if isinstance(alpha.get("claims"), dict) else None,
        "checks": checks,
        "checks_pass_all": checks_pass,
        "checks_failed": checks_failed,
        "checks_pending": checks_pending,
        "candidate": bool(candidate),
        "effective": bool(effective),
        "book_size": book_size,
        "pnl_path": pnl_path,
        "pnl_days": len(pnl_rows),
        "pnl_start": pnl_rows[0][0] if pnl_rows else None,
        "pnl_end": pnl_rows[-1][0] if pnl_rows else None,
    }


def load_registry(path: Path = REGISTRY_PATH) -> dict[str, Any]:
    if not path.exists():
        return {"generated_at": None, "account": None, "count": 0, "alphas": []}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("registry must be a JSON object")
    payload.setdefault("alphas", [])
    return payload


def save_registry(alphas: list[dict[str, Any]], account: str | None = None, path: Path = REGISTRY_PATH) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    unique = {str(alpha["id"]): alpha for alpha in alphas if alpha.get("id")}
    ordered = sorted(
        unique.values(),
        key=lambda alpha: (
            str(alpha.get("date_submitted") or ""),
            str(alpha.get("date_created") or ""),
            str(alpha.get("id")),
        ),
        reverse=True,
    )
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "account": account,
        "count": len(ordered),
        "alphas": ordered,
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return payload


def ingest_browser_export(
    export_path: Path,
    registry_path: Path = REGISTRY_PATH,
    merge: bool = True,
) -> dict[str, Any]:
    from alpha_agent.brain.failures import apply_failure_classification
    from alpha_agent.brain.hashing import populate_from_registry
    from alpha_agent.brain.ledger import ledger_summary, record_trial
    from alpha_agent.brain.lineage import LineageGraph
    from alpha_agent.brain.pool import apply_pool_metrics
    from alpha_agent.brain.statistics import apply_statistics
    from alpha_agent.brain.stress import apply_stress

    payload = json.loads(Path(export_path).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        entries = payload
        account = None
        export_source = "browser_import"
        export_budget = "backfill"
    elif isinstance(payload, dict):
        entries = payload.get("alphas", [])
        account = payload.get("account")
        export_source = str(payload.get("source") or "browser_import")
        export_budget = str(payload.get("search_budget_id") or "backfill")
    else:
        raise ValueError("export must be a JSON object or list")
    if not isinstance(entries, list):
        raise ValueError("export.alphas must be a list")

    pnl_root = Path(registry_path).parent
    existing = {str(alpha["id"]): alpha for alpha in load_registry(registry_path).get("alphas", [])} if merge else {}
    added = 0
    updated = 0
    no_pnl = 0
    imported: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if "alpha" in entry:
            alpha_payload = entry.get("alpha") or {}
            pnl_payload = entry.get("pnl")
        else:
            alpha_payload = entry
            pnl_payload = entry.get("pnl")
        if not isinstance(alpha_payload, dict):
            continue
        alpha_id = str(alpha_payload.get("id", "")).strip()
        if not alpha_id:
            continue
        previous = existing.get(alpha_id)
        if pnl_payload is None and previous and previous.get("pnl_path"):
            try:
                previous_rows = load_pnl(previous["pnl_path"], root=pnl_root)
                pnl_payload = {"records": [[date, value] for date, value in previous_rows]}
            except FileNotFoundError:
                pnl_payload = None
        normalized = normalize_alpha(alpha_payload, pnl_payload, pnl_root=pnl_root)
        if normalized["pnl_path"] is None:
            no_pnl += 1
            if previous and previous.get("pnl_path"):
                normalized["pnl_path"] = previous["pnl_path"]
                normalized["pnl_days"] = previous.get("pnl_days", 0)
                normalized["pnl_start"] = previous.get("pnl_start")
                normalized["pnl_end"] = previous.get("pnl_end")
        for key in ("family", "parent_ids", "mutation", "search_budget_id", "prompt_hash", "model", "literature", "claims"):
            if not normalized.get(key) and previous and previous.get(key):
                normalized[key] = previous[key]
        normalized["search_budget_id"] = normalized.get("search_budget_id") or str(
            alpha_payload.get("search_budget_id") or entry.get("search_budget_id") or export_budget
        )
        normalized["prompt_hash"] = normalized.get("prompt_hash") or alpha_payload.get("prompt_hash") or entry.get("prompt_hash")
        normalized["model"] = normalized.get("model") or alpha_payload.get("model") or entry.get("model")
        normalized["import_source"] = str(entry.get("source") or alpha_payload.get("source") or export_source)
        # The platform rewrites some field names, so the expression it stores is
        # not always the one that was submitted. Keeping the submitted form is
        # what lets the planner see that an aliased field has already been tried
        # instead of probing it again every cycle.
        submitted = (
            entry.get("submitted_expression")
            or alpha_payload.get("submitted_expression")
            or (previous or {}).get("submitted_expression")
        )
        submitted = str(submitted).strip() if submitted else ""
        if submitted and submitted != normalized["expression"]:
            normalized["submitted_expression"] = submitted
        if alpha_id in existing:
            updated += 1
        else:
            added += 1
        existing[alpha_id] = normalized
        imported.append(normalized)

    result = save_registry(list(existing.values()), account=account, path=registry_path)
    lineage_path = Path(registry_path).parent / "lineage.json"
    graph = LineageGraph.load(lineage_path)
    graph.merge_registry(result)
    graph.infer_skeleton_edges(result)
    graph.save(lineage_path)
    for alpha in result.get("alphas", []):
        if isinstance(alpha, dict) and alpha.get("id"):
            alpha["parent_ids"] = sorted(graph.parents(str(alpha["id"])))
    failure_counts = apply_failure_classification(result, lineage=graph)
    statistics_summary = apply_statistics(
        result,
        pnl_root=pnl_root,
        ledger_path=Path(registry_path).parent / "search_ledger.jsonl",
    )
    stress_summary = apply_stress(result, pnl_root=pnl_root)
    pool_summary = apply_pool_metrics(result, pnl_root=pnl_root)
    result = save_registry(result.get("alphas", []), account=account, path=registry_path)
    cache_path = Path(registry_path).parent / "simulation_cache.json"
    populate_from_registry(result, path=cache_path)
    for alpha in imported:
        record_trial(
            str(alpha.get("expression") or ""),
            alpha.get("settings") or {},
            search_budget_id=str(alpha.get("search_budget_id") or export_budget),
            source=str(alpha.get("import_source") or export_source),
            alpha_id=str(alpha.get("id")),
            status=str(alpha.get("status") or "UNKNOWN"),
            metrics=alpha.get("metrics") or {},
            test_metrics=alpha.get("test_metrics") or {},
            parent_ids=alpha.get("parent_ids") or [],
            mutation=alpha.get("mutation") or {},
            prompt_hash=alpha.get("prompt_hash"),
            model=alpha.get("model"),
            failure_codes=alpha.get("failure_codes") or [],
            notes="browser export import",
            path=Path(registry_path).parent / "search_ledger.jsonl",
        )
    return {
        "count": result["count"],
        "added": added,
        "updated": updated,
        "without_pnl": no_pnl,
        "registry": str(registry_path),
        "generated_at": result["generated_at"],
        "lineage": graph.summary(),
        "failure_counts": failure_counts,
        "statistics": statistics_summary,
        "stress": stress_summary,
        "pool": pool_summary,
        "ledger": ledger_summary(Path(registry_path).parent / "search_ledger.jsonl"),
        "cache_entries": len(json.loads(cache_path.read_text(encoding="utf-8")).get("entries", {})),
    }


def load_pnl(pnl_path: str, root: Path = BRAIN_ROOT) -> list[tuple[str, float]]:
    target = Path(root) / pnl_path
    if not target.exists():
        raise FileNotFoundError(target)
    rows: list[tuple[str, float]] = []
    with target.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            value = _as_float(row.get("pnl"))
            if value is None:
                continue
            rows.append((str(row.get("date", ""))[:10], value))
    return rows
