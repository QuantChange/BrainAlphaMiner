from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from alpha_agent.brain.hashing import BRAIN_ROOT

FAILURE_MEMORY_PATH = BRAIN_ROOT / "failure_memory.json"
REPAIR_RULES = {
    "LOW_SHARPE": ["change_mechanism", "add_quality_overlay", "test_shorter_lookback"],
    "LOW_FITNESS": ["reduce_turnover", "add_decay", "simplify_expression"],
    "HIGH_TURNOVER": ["add_decay", "smooth_signal", "use_trade_when"],
    "CONCENTRATED_WEIGHT": ["rank_signal", "group_neutralize", "fill_nan"],
    "LOW_SUB_UNIVERSE_SHARPE": ["add_large_cap_quality", "change_universe", "change_neutralization"],
    "SELF_CORRELATION": ["change_data_field", "change_mechanism", "avoid_lookback_clone"],
    "OOS_DECAY": ["shorten_lookback", "test_regime_stability", "add_quality_overlay"],
    "OOS_WEAK": ["inspect_test_period", "test_alternative_universe", "change_mechanism"],
    "IS_OOS_DIVERGENCE": ["inspect_is_window", "test_decay", "test_shorter_lookback"],
    "LITERATURE_REJECTED": ["split_claims", "replace_hypothesis", "find_stronger_evidence"],
    "DUPLICATE_FAMILY": ["change_data_field", "change_mechanism", "inspect_lineage"],
    "POOL_REDUNDANT": ["change_data_field", "change_mechanism", "target_independent_source"],
    "CLAIM_UNRESOLVED": ["split_claims", "use_component_evidence", "replace_hypothesis"],
}
FIELD_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")


def _numeric(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _derived_codes(alpha: dict[str, Any]) -> list[str]:
    codes = [str(code) for code in (alpha.get("failure_codes") or [])]
    pool = alpha.get("pool") or {}
    if pool.get("available"):
        if _numeric(pool.get("max_abs_corr")) >= 0.7 or _numeric(pool.get("marginal_sharpe")) <= 0:
            codes.append("POOL_REDUNDANT")
    claims = alpha.get("claims") or {}
    if claims and not claims.get("claim_gate_pass"):
        codes.append("CLAIM_UNRESOLVED")
    return sorted(set(codes))


def build_failure_memory(registry: dict[str, Any], ledger: dict[str, Any] | None = None) -> dict[str, Any]:
    failure_counts: dict[str, int] = {}
    repair_counts: dict[str, int] = {}
    family_stats: dict[str, dict[str, Any]] = {}
    field_failures: dict[str, int] = {}
    field_successes: dict[str, int] = {}
    successful_patterns: list[dict[str, Any]] = []
    for alpha in registry.get("alphas", []):
        if not isinstance(alpha, dict):
            continue
        codes = _derived_codes(alpha)
        family = str(alpha.get("family") or alpha.get("category") or "unknown")
        stats = family_stats.setdefault(
            family,
            {"total": 0, "successful": 0, "failed": 0, "sharpe_sum": 0.0, "marginal_sum": 0.0, "pool_count": 0},
        )
        stats["total"] += 1
        metrics = alpha.get("metrics") or {}
        stats["sharpe_sum"] += _numeric(metrics.get("sharpe"))
        pool = alpha.get("pool") or {}
        if pool.get("available"):
            stats["pool_count"] += 1
            stats["marginal_sum"] += _numeric(pool.get("marginal_sharpe"))
        successful = str(alpha.get("status")) == "ACTIVE" or bool(alpha.get("effective"))
        if successful:
            stats["successful"] += 1
            successful_patterns.append(
                {
                    "id": alpha.get("id"),
                    "family": family,
                    "expression": alpha.get("expression"),
                    "sharpe": metrics.get("sharpe"),
                    "marginal_sharpe": pool.get("marginal_sharpe"),
                    "max_abs_corr": pool.get("max_abs_corr"),
                }
            )
        else:
            stats["failed"] += 1
        expression = str(alpha.get("expression") or "")
        fields = {token for token in FIELD_RE.findall(expression) if token not in {"rank", "ts_rank", "ts_mean", "ts_delta", "ts_std_dev", "ts_delay", "group_neutralize", "bucket", "trade_when", "if_else", "is_nan", "abs", "log", "sign"}}
        for field in fields:
            if successful:
                field_successes[field] = field_successes.get(field, 0) + 1
            else:
                field_failures[field] = field_failures.get(field, 0) + 1
        for code in codes:
            failure_counts[code] = failure_counts.get(code, 0) + 1
            for action in REPAIR_RULES.get(code, []):
                repair_counts[action] = repair_counts.get(action, 0) + 1
    for stats in family_stats.values():
        stats["success_rate"] = stats["successful"] / stats["total"] if stats["total"] else 0.0
        stats["mean_sharpe"] = stats["sharpe_sum"] / stats["total"] if stats["total"] else 0.0
        stats["mean_marginal_sharpe"] = stats["marginal_sum"] / stats["pool_count"] if stats["pool_count"] else None
        stats.pop("sharpe_sum", None)
        stats.pop("marginal_sum", None)
    avoid_families = [
        family
        for family, stats in sorted(family_stats.items(), key=lambda item: (item[1]["success_rate"], -item[1]["total"]))
        if stats["total"] >= 2 and stats["successful"] == 0
    ]
    promising_families = [
        family
        for family, stats in sorted(family_stats.items(), key=lambda item: (-item[1]["success_rate"], -item[1]["total"]))
        if stats["successful"] > 0
    ]
    return {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "n_alphas": len(registry.get("alphas", [])),
        "failure_counts": dict(sorted(failure_counts.items(), key=lambda item: -item[1])),
        "repair_actions": dict(sorted(repair_counts.items(), key=lambda item: -item[1])),
        "family_stats": family_stats,
        "avoid_families": avoid_families[:20],
        "promising_families": promising_families[:20],
        "field_failures": dict(sorted(field_failures.items(), key=lambda item: -item[1])[:40]),
        "field_successes": dict(sorted(field_successes.items(), key=lambda item: -item[1])[:40]),
        "successful_patterns": successful_patterns[-20:],
        "ledger": ledger or {},
    }


def save_failure_memory(memory: dict[str, Any], path: Path = FAILURE_MEMORY_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(memory, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def load_failure_memory(path: Path = FAILURE_MEMORY_PATH) -> dict[str, Any]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def memory_feedback(memory: dict[str, Any]) -> str:
    failures = memory.get("failure_counts", {})
    repairs = memory.get("repair_actions", {})
    avoid = memory.get("avoid_families", [])
    promising = memory.get("promising_families", [])
    return (
        "Failure memory:\n"
        f"- most common failures: {json.dumps(failures, ensure_ascii=False)}\n"
        f"- preferred repairs: {json.dumps(repairs, ensure_ascii=False)}\n"
        f"- families with no success: {', '.join(avoid) or 'none'}\n"
        f"- families with evidence of success: {', '.join(promising) or 'none'}\n"
        "Use failure memory to propose a repair or a genuinely new mechanism. Do not repeat a failed family "
        "with only a lookback change; change the data mechanism or add an independent confirmation component."
    )
