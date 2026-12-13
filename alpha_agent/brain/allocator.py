from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from alpha_agent.brain.feedback import feedback_bias, load_feedback
from alpha_agent.brain.verifier import verify_expression

FIELD_GROUPS = {
    "fundamental": {"operating_income", "ebitda", "enterprise_value", "sales", "cogs", "assets", "bookvalue_ps", "return_equity", "eps", "cashflow_op", "net_income", "debt", "equity", "capex"},
    "price_volume": {"close", "open", "high", "low", "volume", "returns", "cap", "adv20", "vwap"},
    "option": {"implied_volatility_call_30", "implied_volatility_put_30", "implied_volatility_call_120", "implied_volatility_put_120", "historical_volatility_120"},
}
UNIVERSES = ("TOP500", "TOP1000", "TOP3000")
NEUTRALIZATIONS = ("MARKET", "INDUSTRY", "SUBINDUSTRY")
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_])")
CALL_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(")
IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")


def _features(candidate: dict[str, Any], settings: dict[str, Any], feedback_path: Any = None) -> dict[str, float]:
    expression = str(candidate.get("expression") or "")
    calls = CALL_RE.findall(expression)
    identifiers = set(IDENT_RE.findall(expression)) - set(calls)
    numbers = [float(value) for value in NUMBER_RE.findall(expression) if float(value) > 1]
    verification = candidate.get("verification") or verify_expression(expression, settings)
    literature = candidate.get("literature") or {}
    features: dict[str, float] = {
        "operator_count": float(len(calls)),
        "field_count": float(len(identifiers)),
        "expression_length": float(len(expression)),
        "max_number": float(max(numbers) if numbers else 0.0),
        "has_rank": float("rank(" in expression),
        "has_ts_rank": float("ts_rank(" in expression),
        "has_neutralize": float("group_neutralize(" in expression),
        "has_trade_when": float("trade_when(" in expression),
        "has_if_else": float("if_else(" in expression),
        "warning_count": float(len(verification.get("warnings") or [])),
        "error_count": float(len(verification.get("errors") or [])),
        "literature_score": float(literature.get("economic_score") or 0.0),
        "parent_count": float(len(candidate.get("parent_ids") or [])),
        "feedback_bias": feedback_bias(str(candidate.get("id") or ""), expression, path=feedback_path),
    }
    for group, fields in FIELD_GROUPS.items():
        features[f"has_{group}"] = float(bool(identifiers & fields))
    for universe in UNIVERSES:
        features[f"universe_{universe}"] = float(str(settings.get("universe")) == universe)
    for neutralization in NEUTRALIZATIONS:
        features[f"neutralization_{neutralization}"] = float(str(settings.get("neutralization")) == neutralization)
    features["decay"] = float(settings.get("decay") or 0.0)
    return features


def _vector(features: dict[str, float], names: list[str]) -> np.ndarray:
    return np.asarray([float(features.get(name, 0.0)) for name in names], dtype=float)


def _training_rows(registry: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rows: list[dict[str, float]] = []
    targets: list[float] = []
    for alpha in registry.get("alphas", []):
        if not isinstance(alpha, dict):
            continue
        metrics = alpha.get("metrics") or {}
        sharpe = metrics.get("sharpe")
        if sharpe is None:
            continue
        try:
            target = float(sharpe)
        except (TypeError, ValueError):
            continue
        rows.append(_features(alpha, alpha.get("settings") or {}))
        targets.append(max(-2.0, min(4.0, target)))
    names = sorted({name for row in rows for name in row}) or ["operator_count"]
    matrix = np.asarray([_vector(row, names) for row in rows], dtype=float) if rows else np.empty((0, len(names)))
    return matrix, np.asarray(targets, dtype=float), names


def _pool_training_rows(registry: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    rows: list[dict[str, float]] = []
    marginal: list[float] = []
    correlation: list[float] = []
    for alpha in registry.get("alphas", []):
        if not isinstance(alpha, dict):
            continue
        pool = alpha.get("pool") or {}
        if not pool.get("available"):
            continue
        try:
            marginal_value = float(pool.get("marginal_sharpe"))
            correlation_value = float(pool.get("max_abs_corr"))
        except (TypeError, ValueError):
            continue
        rows.append(_features(alpha, alpha.get("settings") or {}))
        marginal.append(marginal_value)
        correlation.append(correlation_value)
    names = sorted({name for row in rows for name in row}) or ["operator_count"]
    matrix = np.asarray([_vector(row, names) for row in rows], dtype=float) if rows else np.empty((0, len(names)))
    return matrix, np.asarray(marginal, dtype=float), np.asarray(correlation, dtype=float), names


def _fit_ridge(matrix: np.ndarray, targets: np.ndarray, names: list[str]) -> tuple[np.ndarray | None, float, np.ndarray | None]:
    if len(targets) < 5 or matrix.size == 0:
        return None, 1.0, None
    design = np.column_stack([np.ones(len(matrix)), matrix])
    ridge = 1.0
    gram = design.T @ design + ridge * np.eye(design.shape[1])
    coefficients = np.linalg.solve(gram, design.T @ targets)
    residuals = targets - design @ coefficients
    residual_std = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 1.0
    inverse = np.linalg.inv(gram)
    return coefficients, residual_std, inverse


def rank_candidates(
    candidates: list[dict[str, Any]],
    registry: dict[str, Any],
    settings: dict[str, Any] | None = None,
    exploration: float = 0.35,
    feedback_path: Any = None,
) -> list[dict[str, Any]]:
    settings = settings or {}
    matrix, targets, names = _training_rows(registry)
    pool_matrix, marginal_targets, correlation_targets, pool_names = _pool_training_rows(registry)
    sharpe_coefficients, sharpe_std, sharpe_inverse = _fit_ridge(matrix, targets, names)
    marginal_coefficients, marginal_std, marginal_inverse = _fit_ridge(pool_matrix, marginal_targets, pool_names)
    correlation_coefficients, correlation_std, correlation_inverse = _fit_ridge(pool_matrix, correlation_targets, pool_names)
    results: list[dict[str, Any]] = []
    family_counts: dict[str, int] = {}
    for alpha in registry.get("alphas", []):
        family = str(alpha.get("family") or alpha.get("category") or "unknown")
        family_counts[family] = family_counts.get(family, 0) + 1
    for candidate in candidates:
        features = _features(candidate, settings, feedback_path=feedback_path)
        vector = _vector(features, names)
        if sharpe_coefficients is not None:
            design_vector = np.concatenate([np.ones(1), vector])
            prediction = float(design_vector @ sharpe_coefficients)
            leverage = float(design_vector @ sharpe_inverse @ design_vector)
            uncertainty = sharpe_std * math.sqrt(max(1.0, leverage))
        else:
            prediction = 0.5 * features.get("literature_score", 0.0) + 0.2 * features.get("has_rank", 0.0)
            uncertainty = 1.0
        pool_vector = _vector(features, pool_names)
        predicted_marginal = 0.0
        predicted_correlation = 0.7
        pool_uncertainty = 1.0
        if marginal_coefficients is not None:
            pool_design = np.concatenate([np.ones(1), pool_vector])
            predicted_marginal = float(pool_design @ marginal_coefficients)
            predicted_correlation = float(pool_design @ correlation_coefficients)
            pool_uncertainty = marginal_std * math.sqrt(max(1.0, float(pool_design @ marginal_inverse @ pool_design)))
        utility = prediction + 2.0 * predicted_marginal - 1.0 * predicted_correlation
        family = str(candidate.get("family") or "unknown")
        family_bonus = exploration / math.sqrt(1.0 + family_counts.get(family, 0))
        ucb = utility + exploration * (uncertainty + 0.5 * pool_uncertainty) + family_bonus + features.get("feedback_bias", 0.0)
        results.append(
            {
                **candidate,
                "allocator": {
                    "predicted_sharpe": prediction,
                    "predicted_marginal_sharpe": predicted_marginal,
                    "predicted_max_abs_corr": predicted_correlation,
                    "utility": utility,
                    "uncertainty": uncertainty,
                    "pool_uncertainty": pool_uncertainty,
                    "ucb_score": ucb,
                    "family": family,
                    "family_observations": family_counts.get(family, 0),
                    "features": features,
                },
            }
        )
    results.sort(key=lambda item: float(item["allocator"]["ucb_score"]), reverse=True)
    for index, item in enumerate(results, 1):
        item["allocator"]["rank"] = index
    return results


def allocate(candidates: list[dict[str, Any]], registry: dict[str, Any], budget: int, settings: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    ranked = rank_candidates(candidates, registry, settings=settings)
    return ranked[: max(0, int(budget))]


def allocator_summary(registry: dict[str, Any]) -> dict[str, Any]:
    matrix, targets, names = _training_rows(registry)
    pool_matrix, marginal_targets, correlation_targets, pool_names = _pool_training_rows(registry)
    return {
        "training_rows": int(len(targets)),
        "pool_training_rows": int(len(marginal_targets)),
        "feature_count": len(names),
        "pool_feature_count": len(pool_names),
        "feature_names": names,
        "pool_feature_names": pool_names,
        "feedback_records": len(load_feedback()),
    }
