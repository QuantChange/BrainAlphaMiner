"""Out-of-sample evaluation for the allocator.

A ranking model is only useful if picking its top-K beats picking at random. That
is the number this harness produces, by walking forward through the registry:
train on everything created before a cut date, score what came after, then
compare the realised Sharpe of the top-K against the pool average.

In-sample fit is deliberately not reported as a headline number. The allocator
was already badly miscalibrated in-sample, so a low training error would mean
nothing.
"""

from __future__ import annotations

import json
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

Ranker = Callable[[list[dict[str, Any]], dict[str, Any]], list[dict[str, Any]]]


def _created(alpha: dict[str, Any]) -> str:
    return str(alpha.get("date_created") or alpha.get("date_modified") or "")


def _sharpe(alpha: dict[str, Any]) -> float | None:
    value = (alpha.get("metrics") or {}).get("sharpe")
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _spearman(left: list[float], right: list[float]) -> float | None:
    if len(left) < 5 or len(left) != len(right):
        return None

    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        index = 0
        while index < len(order):
            end = index
            while end + 1 < len(order) and values[order[end + 1]] == values[order[index]]:
                end += 1
            average = (index + end) / 2.0 + 1.0
            for position in range(index, end + 1):
                out[order[position]] = average
            index = end + 1
        return out

    left_ranks = ranks(left)
    right_ranks = ranks(right)
    mean_left = statistics.fmean(left_ranks)
    mean_right = statistics.fmean(right_ranks)
    covariance = sum(
        (a - mean_left) * (b - mean_right) for a, b in zip(left_ranks, right_ranks)
    )
    variance_left = sum((a - mean_left) ** 2 for a in left_ranks)
    variance_right = sum((b - mean_right) ** 2 for b in right_ranks)
    if variance_left <= 0 or variance_right <= 0:
        return None
    return covariance / (variance_left * variance_right) ** 0.5


def _candidate(alpha: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": alpha.get("id"),
        "family": alpha.get("family"),
        "expression": alpha.get("expression"),
        "settings": alpha.get("settings") or {},
        "parent_ids": alpha.get("parent_ids") or [],
    }


def evaluate(
    registry: dict[str, Any],
    ranker: Ranker,
    folds: int = 5,
    top_fraction: float = 0.2,
) -> dict[str, Any]:
    """Walk forward through the registry and score the ranker's top picks."""
    rows = [
        alpha
        for alpha in registry.get("alphas", [])
        if isinstance(alpha, dict)
        and _sharpe(alpha) is not None
        and _created(alpha)
    ]
    rows.sort(key=_created)
    if len(rows) < folds * 10:
        return {"error": f"not enough dated rows: {len(rows)}"}

    size = len(rows) // folds
    predicted: list[float] = []
    realised: list[float] = []
    picked_realised: list[float] = []
    baseline_realised: list[float] = []
    fold_reports: list[dict[str, Any]] = []

    for index in range(1, folds):
        train = rows[: index * size]
        test = rows[index * size : (index + 1) * size]
        if not test:
            continue
        train_registry = {"alphas": train}
        scored = ranker([_candidate(alpha) for alpha in test], train_registry)
        by_id = {str(alpha.get("id")): alpha for alpha in test}
        ordered: list[tuple[float, float]] = []
        for item in scored:
            alpha = by_id.get(str(item.get("id")))
            if alpha is None:
                continue
            score = float((item.get("allocator") or {}).get("ucb_score", 0.0))
            ordered.append((score, _sharpe(alpha) or 0.0))
        if not ordered:
            continue
        ordered.sort(key=lambda pair: pair[0], reverse=True)
        cutoff = max(1, int(len(ordered) * top_fraction))
        top = [value for _, value in ordered[:cutoff]]
        everything = [value for _, value in ordered]
        predicted.extend(score for score, _ in ordered)
        realised.extend(everything)
        picked_realised.extend(top)
        baseline_realised.extend(everything)
        fold_reports.append(
            {
                "train": len(train),
                "test": len(test),
                "top_mean": round(statistics.fmean(top), 4),
                "all_mean": round(statistics.fmean(everything), 4),
                "lift": round(statistics.fmean(top) - statistics.fmean(everything), 4),
            }
        )

    if not picked_realised:
        return {"error": "no fold produced a ranking"}

    top_mean = statistics.fmean(picked_realised)
    base_mean = statistics.fmean(baseline_realised)
    hit_rate_top = sum(1 for value in picked_realised if abs(value) >= 1.25) / len(picked_realised)
    hit_rate_all = sum(1 for value in baseline_realised if abs(value) >= 1.25) / len(baseline_realised)
    return {
        "n_scored": len(realised),
        "folds": len(fold_reports),
        "spearman": None if _spearman(predicted, realised) is None else round(_spearman(predicted, realised), 4),
        "top_mean_sharpe": round(top_mean, 4),
        "baseline_mean_sharpe": round(base_mean, 4),
        "lift": round(top_mean - base_mean, 4),
        "top_hit_rate": round(hit_rate_top, 4),
        "baseline_hit_rate": round(hit_rate_all, 4),
        "fold_detail": fold_reports,
    }


def _cli() -> None:
    import sys

    from alpha_agent.brain.allocator import rank_candidates
    from alpha_agent.brain.store import load_registry

    registry = load_registry()
    report = evaluate(registry, lambda candidates, train: rank_candidates(candidates, train))
    json.dump(report, sys.stdout, indent=2, ensure_ascii=False)
    print()


if __name__ == "__main__":
    _cli()
