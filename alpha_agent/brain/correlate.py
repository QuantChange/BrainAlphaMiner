"""The correlation gate that decides whether a passing alpha is actually new.

BRAIN's self-correlation check only compares against *submitted* alphas, so two
unsubmitted candidates can both report PASS and still be the same factor. Every
duplicate submission in this project was caught by measuring the candidates
against each other by hand, which is exactly the kind of step that has to move
into the system.
"""

from __future__ import annotations

from typing import Any, Iterable

from alpha_agent.brain.store import BRAIN_ROOT, load_pnl

SELF_CORRELATION_LIMIT = 0.70
# Two candidates this close are the same alpha with different parameters, so
# submitting both is not diversification.
MUTUAL_CORRELATION_LIMIT = 0.90


def _series(pnl_path: str | None) -> dict[str, float]:
    if not pnl_path:
        return {}
    try:
        rows = load_pnl(pnl_path, root=BRAIN_ROOT)
    except (OSError, ValueError, TypeError):
        return {}
    return {str(date): float(value) for date, value in rows}


def pearson(left: dict[str, float], right: dict[str, float]) -> float | None:
    """Correlation of two daily PnL series over their overlapping dates."""
    if not left or not right:
        return None
    dates = sorted(set(left) & set(right))
    if len(dates) < 30:
        return None
    count = len(dates)
    mean_left = sum(left[date] for date in dates) / count
    mean_right = sum(right[date] for date in dates) / count
    covariance = 0.0
    variance_left = 0.0
    variance_right = 0.0
    for date in dates:
        delta_left = left[date] - mean_left
        delta_right = right[date] - mean_right
        covariance += delta_left * delta_right
        variance_left += delta_left * delta_left
        variance_right += delta_right * delta_right
    if variance_left <= 0 or variance_right <= 0:
        return None
    return covariance / (variance_left * variance_right) ** 0.5


def series_from_registry(registry: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Daily PnL for every alpha in the registry that has one stored."""
    result: dict[str, dict[str, float]] = {}
    for alpha in registry.get("alphas", []):
        if not isinstance(alpha, dict):
            continue
        alpha_id = str(alpha.get("id") or "")
        if not alpha_id:
            continue
        series = _series(alpha.get("pnl_path"))
        if series:
            result[alpha_id] = series
    return result


def submitted_ids(registry: dict[str, Any]) -> list[str]:
    return [
        str(alpha.get("id"))
        for alpha in registry.get("alphas", [])
        if isinstance(alpha, dict)
        and str(alpha.get("status") or "").upper() == "ACTIVE"
        and alpha.get("id")
    ]


def gate(
    candidate_id: str,
    series: dict[str, dict[str, float]],
    active: Iterable[str],
    limit: float = SELF_CORRELATION_LIMIT,
) -> dict[str, Any]:
    """Compare one candidate against the submitted pool."""
    candidate = series.get(candidate_id)
    if not candidate:
        return {"result": "UNKNOWN", "reason": "no PnL stored for the candidate", "max": None}
    worst: float | None = None
    worst_id: str | None = None
    for alpha_id in active:
        if alpha_id == candidate_id:
            continue
        other = series.get(alpha_id)
        if not other:
            continue
        value = pearson(candidate, other)
        if value is None:
            continue
        if worst is None or abs(value) > abs(worst):
            worst = value
            worst_id = alpha_id
    if worst is None:
        return {"result": "UNKNOWN", "reason": "no comparable submitted alpha", "max": None}
    passed = abs(worst) <= limit
    return {
        "result": "PASS" if passed else "FAIL",
        "reason": (
            f"max |correlation| {abs(worst):.4f} against {worst_id} "
            f"({'within' if passed else 'above'} the {limit:.2f} limit)"
        ),
        "max": worst,
        "against": worst_id,
    }


def mutual(
    candidate_ids: list[str],
    series: dict[str, dict[str, float]],
    limit: float = MUTUAL_CORRELATION_LIMIT,
) -> dict[str, Any]:
    """Group passing candidates into independent sets.

    Candidates above ``limit`` against each other are the same alpha with
    different parameters, so only one per group can ever be submitted.
    """
    groups: list[list[str]] = []
    pairs: list[dict[str, Any]] = []
    for index, left_id in enumerate(candidate_ids):
        placed = False
        for group in groups:
            value = pearson(series.get(left_id, {}), series.get(group[0], {}))
            if value is not None and abs(value) > limit:
                group.append(left_id)
                pairs.append({"a": group[0], "b": left_id, "correlation": round(value, 4)})
                placed = True
                break
        if not placed:
            groups.append([left_id])
    return {
        "groups": groups,
        "independent_count": len(groups),
        "correlated_pairs": pairs,
    }
