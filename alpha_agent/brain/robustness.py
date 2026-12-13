from __future__ import annotations

import itertools
import json
import re
from pathlib import Path
from typing import Any, Iterable

NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(?![A-Za-z0-9_])")


def _as_number(text: str) -> int | float:
    value = float(text)
    if value.is_integer() and "e" not in text.lower() and "." not in text:
        return int(value)
    return value


def extract_numeric_parameters(expression: str) -> list[dict[str, Any]]:
    parameters: list[dict[str, Any]] = []
    for match in NUMBER_RE.finditer(expression):
        text = match.group(1)
        try:
            value = _as_number(text)
        except ValueError:
            continue
        if abs(float(value)) <= 1.0:
            continue
        parameters.append(
            {
                "start": match.start(1),
                "end": match.end(1),
                "text": text,
                "value": value,
            }
        )
    return parameters


def _scaled(value: int | float, factor: float) -> int | float:
    if isinstance(value, int):
        return max(1, int(round(value * factor)))
    return float(value * factor)


def _render(expression: str, parameters: list[dict[str, Any]], values: Iterable[int | float]) -> str:
    replacements = []
    for parameter, value in zip(parameters, values):
        if isinstance(value, float):
            text = f"{value:.10g}"
        else:
            text = str(value)
        replacements.append((parameter["start"], parameter["end"], text))
    rendered = expression
    for start, end, text in sorted(replacements, reverse=True):
        rendered = rendered[:start] + text + rendered[end:]
    return rendered


def generate_brain_variants(
    expression: str,
    factors: tuple[float, ...] = (0.6, 0.8, 1.2, 1.4),
    max_variants: int = 64,
) -> list[dict[str, Any]]:
    """Full Cartesian grid of numeric hyperparameters, capped for safety.

    BRAIN Fast Expression field names may contain digits (e.g. call_120), so
    only numeric tokens outside identifiers are treated as parameters.
    """
    parameters = extract_numeric_parameters(expression)
    if not parameters:
        return []
    grids: list[list[int | float]] = []
    for parameter in parameters:
        values = {parameter["value"]}
        for factor in factors:
            values.add(_scaled(parameter["value"], factor))
        grids.append(sorted(values, key=lambda value: float(value)))
    variants: list[dict[str, Any]] = []
    for combination in itertools.product(*grids):
        if all(value == parameter["value"] for value, parameter in zip(combination, parameters)):
            continue
        variants.append(
            {
                "expression": _render(expression, parameters, combination),
                "changes": {
                    str(parameter["value"]): value for parameter, value in zip(parameters, combination)
                    if value != parameter["value"]
                },
            }
        )
        if max_variants > 0 and len(variants) >= max_variants:
            break
    return variants


def _checks_pass(result: dict[str, Any]) -> bool:
    checks = result.get("checks") or []
    return bool(checks) and not any(str(check.get("result", "")).upper() == "FAIL" for check in checks)


def _metric(result: dict[str, Any], key: str) -> float:
    metrics = result.get("metrics") or {}
    value = metrics.get(key, result.get(key))
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def evaluate_brain_robustness(
    base: dict[str, Any],
    variants: list[dict[str, Any]],
    oos: dict[str, Any] | None = None,
    min_variants: int = 3,
    min_positive_ratio: float = 0.7,
) -> dict[str, Any]:
    variant_sharpe = [_metric(item, "sharpe") for item in variants]
    variant_fitness = [_metric(item, "fitness") for item in variants]
    positive_sharpe_ratio = (
        sum(value > 0 for value in variant_sharpe) / len(variant_sharpe) if variant_sharpe else 0.0
    )
    positive_fitness_ratio = (
        sum(value > 0 for value in variant_fitness) / len(variant_fitness) if variant_fitness else 0.0
    )
    reasons: list[str] = []
    if len(variants) < min_variants:
        reasons.append(f"fewer than {min_variants} variants")
    if not _checks_pass(base):
        reasons.append("base alpha has a failed submission check")
    if positive_sharpe_ratio < min_positive_ratio:
        reasons.append(f"variant Sharpe positive ratio {positive_sharpe_ratio:.2f} < {min_positive_ratio:.2f}")
    if positive_fitness_ratio < min_positive_ratio:
        reasons.append(f"variant Fitness positive ratio {positive_fitness_ratio:.2f} < {min_positive_ratio:.2f}")
    oos_metrics: dict[str, float] = {}
    if oos is None:
        reasons.append("missing OOS result")
    else:
        oos_metrics = {
            "sharpe": _metric(oos, "sharpe"),
            "fitness": _metric(oos, "fitness"),
            "turnover": _metric(oos, "turnover"),
        }
        if not _checks_pass(oos):
            reasons.append("OOS alpha has a failed submission check")
        if oos_metrics["sharpe"] <= 0:
            reasons.append("OOS Sharpe non-positive")
        if oos_metrics["fitness"] <= 0:
            reasons.append("OOS Fitness non-positive")
    return {
        "passed": not reasons,
        "reasons": reasons,
        "n_variants": len(variants),
        "positive_sharpe_ratio": positive_sharpe_ratio,
        "positive_fitness_ratio": positive_fitness_ratio,
        "base": base,
        "variants": variants,
        "oos": oos,
        "oos_metrics": oos_metrics,
    }


def build_brain_jobs(
    candidate: dict[str, str],
    base_settings: dict[str, Any],
    oos_settings: dict[str, Any] | None = None,
    max_variants: int = 64,
) -> list[dict[str, Any]]:
    variants = generate_brain_variants(candidate["expression"], max_variants=max_variants)
    jobs = [
        {
            "job_id": f"{candidate.get('family', 'factor')}__base",
            "kind": "base",
            "expression": candidate["expression"],
            "settings": base_settings,
            "changes": {},
            "verification": candidate.get("verification") or {},
            "allocator": candidate.get("allocator") or {},
        }
    ]
    for index, variant in enumerate(variants, 1):
        jobs.append(
            {
                "job_id": f"{candidate.get('family', 'factor')}__variant_{index:03d}",
                "kind": "variant",
                "expression": variant["expression"],
                "settings": base_settings,
                "changes": variant["changes"],
                "verification": candidate.get("verification") or {},
                "allocator": candidate.get("allocator") or {},
            }
        )
    if oos_settings is not None:
        jobs.append(
            {
                "job_id": f"{candidate.get('family', 'factor')}__oos",
                "kind": "oos",
                "expression": candidate["expression"],
                "settings": oos_settings,
                "changes": {},
                "verification": candidate.get("verification") or {},
                "allocator": candidate.get("allocator") or {},
            }
        )
    return jobs


def write_jobs(jobs: list[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"jobs": jobs}, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_results(path: Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return {str(item.get("job_id")): item for item in payload if isinstance(item, dict)}
    if isinstance(payload, dict):
        items = payload.get("results", payload)
        if isinstance(items, list):
            return {str(item.get("job_id")): item for item in items if isinstance(item, dict)}
        if isinstance(items, dict):
            return items
    raise ValueError("results must be a list or object keyed by job_id")
