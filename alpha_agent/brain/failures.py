from __future__ import annotations

from typing import Any

FAILURE_DEFINITIONS: dict[str, dict[str, Any]] = {
    "SYNTAX_ERROR": {"severity": "blocking", "repair": ["fix_expression_syntax", "rerun_verifier"]},
    "FIELD_NOT_FOUND": {"severity": "blocking", "repair": ["check_field_catalog", "replace_field"]},
    "UNIT_MISMATCH": {"severity": "blocking", "repair": ["rank_or_zscore_before_add", "check_unit_handling"]},
    "LOW_COVERAGE": {"severity": "blocking", "repair": ["choose_higher_coverage_field", "change_universe"]},
    "LOW_SHARPE": {"severity": "blocking", "repair": ["change_mechanism", "add_quality_overlay", "test_shorter_lookback"]},
    "LOW_FITNESS": {"severity": "blocking", "repair": ["reduce_turnover", "add_decay", "simplify_expression"]},
    "LOW_TURNOVER": {"severity": "blocking", "repair": ["reduce_decay", "remove_trade_when", "use_faster_signal"]},
    "HIGH_TURNOVER": {"severity": "blocking", "repair": ["add_decay", "smooth_signal", "use_trade_when"]},
    "CONCENTRATED_WEIGHT": {"severity": "blocking", "repair": ["rank_signal", "group_neutralize", "cap_bucket", "fill_nan"]},
    "LOW_SUB_UNIVERSE_SHARPE": {"severity": "blocking", "repair": ["add_large_cap_quality", "change_universe", "change_neutralization"]},
    "SELF_CORRELATION": {"severity": "blocking", "repair": ["change_data_field", "change_mechanism", "avoid_lookback_clone"]},
    "SELF_CORRELATION_PENDING": {"severity": "info", "repair": ["wait_for_check", "inspect_active_pool"]},
    "MATCHES_COMPETITION": {"severity": "blocking", "repair": ["change_expression", "inspect_competition_rules"]},
    "OOS_DECAY": {"severity": "warning", "repair": ["shorten_lookback", "test_regime_stability", "add_quality_overlay"]},
    "OOS_WEAK": {"severity": "warning", "repair": ["inspect_test_period", "test_alternative_universe", "change_mechanism"]},
    "IS_OOS_DIVERGENCE": {"severity": "warning", "repair": ["inspect_is_window", "test_decay", "test_shorter_lookback"]},
    "OOS_MISSING": {"severity": "warning", "repair": ["run_test_period", "capture_test_metrics"]},
    "NO_PNL": {"severity": "warning", "repair": ["fetch_pnl_recordset", "rerun_simulation"]},
    "LITERATURE_REJECTED": {"severity": "blocking", "repair": ["split_claims", "replace_hypothesis", "find_stronger_evidence"]},
    "LITERATURE_MISSING": {"severity": "info", "repair": ["run_literature_review"]},
    "DUPLICATE_FAMILY": {"severity": "warning", "repair": ["change_data_field", "change_mechanism", "inspect_lineage"]},
    "BROWSER_ERROR": {"severity": "blocking", "repair": ["retry_browser_session", "inspect_page_state"]},
}

CHECK_TO_CODE = {
    "LOW_SHARPE": "LOW_SHARPE",
    "LOW_FITNESS": "LOW_FITNESS",
    "LOW_TURNOVER": "LOW_TURNOVER",
    "HIGH_TURNOVER": "HIGH_TURNOVER",
    "CONCENTRATED_WEIGHT": "CONCENTRATED_WEIGHT",
    "LOW_SUB_UNIVERSE_SHARPE": "LOW_SUB_UNIVERSE_SHARPE",
    "SELF_CORRELATION": "SELF_CORRELATION",
    "MATCHES_COMPETITION": "MATCHES_COMPETITION",
}


def _metric(alpha: dict[str, Any], key: str) -> float | None:
    metrics = alpha.get("metrics") or {}
    value = metrics.get(key)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number


def _test_metric(alpha: dict[str, Any], key: str) -> float | None:
    metrics = alpha.get("test_metrics") or {}
    value = metrics.get(key)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number


def _add(codes: list[str], code: str) -> None:
    if code not in codes:
        codes.append(code)


def classify_alpha(alpha: dict[str, Any], lineage: Any = None) -> dict[str, Any]:
    codes: list[str] = []
    reasons: list[str] = []
    checks = alpha.get("checks") or []
    if not checks:
        _add(codes, "NO_CHECKS")
        reasons.append("no BRAIN submission checks recorded")
    for check in checks:
        name = str(check.get("name") or "")
        result = str(check.get("result") or "").upper()
        if result == "FAIL" and name in CHECK_TO_CODE:
            _add(codes, CHECK_TO_CODE[name])
            reasons.append(f"{name} failed")
        elif result == "PENDING" and name == "SELF_CORRELATION":
            _add(codes, "SELF_CORRELATION_PENDING")
            reasons.append("self-correlation check is pending")

    is_sharpe = _metric(alpha, "sharpe")
    is_fitness = _metric(alpha, "fitness")
    test_sharpe = _test_metric(alpha, "sharpe")
    test_fitness = _test_metric(alpha, "fitness")
    if test_sharpe is None and test_fitness is None:
        _add(codes, "OOS_MISSING")
        reasons.append("test/OOS metrics are missing")
    else:
        if is_sharpe is not None and is_sharpe >= 1.25 and test_sharpe is not None and test_sharpe < 0.5:
            _add(codes, "OOS_DECAY")
            reasons.append(f"IS Sharpe {is_sharpe:.2f} but test Sharpe {test_sharpe:.2f}")
        if is_fitness is not None and is_fitness >= 1.0 and test_fitness is not None and test_fitness < 0.2:
            _add(codes, "OOS_DECAY")
            reasons.append(f"IS Fitness {is_fitness:.2f} but test Fitness {test_fitness:.2f}")
        if is_sharpe is not None and is_sharpe < 1.25 and test_sharpe is not None and test_sharpe >= 1.0:
            _add(codes, "IS_OOS_DIVERGENCE")
            reasons.append(f"IS Sharpe {is_sharpe:.2f} but test Sharpe {test_sharpe:.2f}")
        if test_sharpe is not None and test_sharpe <= 0:
            _add(codes, "OOS_WEAK")
            reasons.append(f"test Sharpe {test_sharpe:.2f} is non-positive")

    if not alpha.get("pnl_path"):
        _add(codes, "NO_PNL")
        reasons.append("PnL recordset is missing")
    literature = alpha.get("literature")
    if isinstance(literature, dict):
        score = literature.get("economic_score")
        decision = str(literature.get("decision") or "").lower()
        if decision == "reject" or (score is not None and float(score) < 0.5):
            _add(codes, "LITERATURE_REJECTED")
            reasons.append("literature gate rejected the candidate")
    else:
        _add(codes, "LITERATURE_MISSING")
        reasons.append("literature review is not attached")

    if lineage is not None and alpha.get("id"):
        parents = lineage.parents(str(alpha["id"])) if hasattr(lineage, "parents") else []
        if parents and alpha.get("status") != "ACTIVE":
            _add(codes, "DUPLICATE_FAMILY")
            reasons.append(f"has {len(parents)} lineage parent(s)")

    if alpha.get("error"):
        _add(codes, "BROWSER_ERROR")
        reasons.append(str(alpha.get("error")))

    repairs: list[str] = []
    severities: list[str] = []
    for code in codes:
        definition = FAILURE_DEFINITIONS.get(code, {})
        severities.append(str(definition.get("severity", "warning")))
        for action in definition.get("repair", []):
            if action not in repairs:
                repairs.append(action)
    blocking = any(severity == "blocking" for severity in severities)
    warning = any(severity == "warning" for severity in severities)
    return {
        "failure_codes": codes,
        "failure_reasons": reasons,
        "repair_actions": repairs,
        "failure_severity": "blocking" if blocking else "warning" if warning else "info" if codes else "none",
        "failure_summary": "; ".join(reasons[:4]),
    }


def apply_failure_classification(registry: dict[str, Any], lineage: Any = None) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for alpha in registry.get("alphas", []):
        if not isinstance(alpha, dict):
            continue
        result = classify_alpha(alpha, lineage=lineage)
        alpha.update(result)
        for code in result["failure_codes"]:
            counts[code] = counts.get(code, 0) + 1
    return counts
