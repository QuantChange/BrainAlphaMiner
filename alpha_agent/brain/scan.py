from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from alpha_agent.brain.fields import load_catalog, usable_fields

DENOMINATORS = {
    "value": ("cap", "enterprise_value", "assets", "sales"),
    "quality": ("assets", "equity", "sales"),
    "analyst": ("cap", "assets", "eps"),
    "balance_sheet": ("assets", "equity", "cap"),
}
TRANSFORMS = ("trend", "change", "level", "ratio_trend")
WINDOWS = (60, 125, 250)


def _field_candidates(field: dict[str, Any], tags: list[str]) -> list[dict[str, Any]]:
    field_id = str(field["id"])
    candidates: list[dict[str, Any]] = []
    for transform in TRANSFORMS:
        if transform == "trend":
            expressions = [f"rank(ts_rank({field_id}, {window}))" for window in WINDOWS]
        elif transform == "change":
            expressions = [f"rank(ts_delta({field_id}, {window}))" for window in WINDOWS]
        elif transform == "level":
            expressions = [f"rank({field_id})"]
        else:
            denominators = next((DENOMINATORS[tag] for tag in tags if tag in DENOMINATORS), ())
            expressions = [
                f"rank(ts_rank({field_id} / {denominator}, {window}))"
                for denominator in denominators
                for window in WINDOWS
            ]
        for expression in expressions:
            candidates.append(
                {
                    "family": f"scan_{'_'.join(tags[:2])}_{field_id}_{transform}",
                    "expression": expression,
                    "hypothesis": f"The {field_id} field contains a predictive mechanism captured by a {transform} transformation.",
                    "rationale": f"Semantic tags: {', '.join(tags)}; coverage={field.get('coverage')}; dataset={field.get('dataset')}.",
                    "scan": {
                        "field": field_id,
                        "tags": tags,
                        "transform": transform,
                        "coverage": field.get("coverage"),
                        "user_count": field.get("user_count"),
                    },
                }
            )
    return candidates


def generate_scan_candidates(
    catalog: dict[str, Any] | None = None,
    max_fields_per_tag: int = 20,
    max_candidates: int = 400,
) -> list[dict[str, Any]]:
    catalog = catalog or load_catalog()
    fields = usable_fields(catalog, min_coverage=0.5, limit=100000)
    by_tag: dict[str, list[dict[str, Any]]] = {}
    for field in fields:
        for tag in field.get("semantic_tags", []):
            by_tag.setdefault(tag, []).append(field)
    selected: list[dict[str, Any]] = []
    seen_fields: set[str] = set()
    for tag in ("price", "value", "quality", "analyst", "sentiment", "liquidity", "volatility", "option", "balance_sheet"):
        for field in by_tag.get(tag, [])[:max_fields_per_tag]:
            if field["id"] in seen_fields:
                continue
            seen_fields.add(field["id"])
            selected.append(field)
    candidates: list[dict[str, Any]] = []
    seen_expressions: set[str] = set()
    for field in selected:
        for candidate in _field_candidates(field, field.get("semantic_tags", [])):
            if candidate["expression"] in seen_expressions:
                continue
            seen_expressions.add(candidate["expression"])
            candidates.append(candidate)
            if len(candidates) >= max_candidates:
                return candidates
    return candidates


HYBRID_TRANSFORMS: dict[str, str] = {
    "trend": "rank(ts_rank({x}, 125))",
    "change": "rank(ts_delta({x}, 60))",
    "level": "rank({x})",
    "decay": "rank(ts_rank(ts_decay_linear({x}, 20), 125))",
    "zscore": "rank(ts_zscore({x}, 125))",
    "avdiff": "rank(ts_av_diff({x}, 125))",
    "scale": "rank(ts_scale({x}, 125))",
    "quantile": "rank(ts_quantile({x}, 125))",
    "argmax": "rank(ts_arg_max({x}, 125))",
    "vol": "rank(ts_std_dev({x}, 125))",
}

HYBRID_RELATIONS: dict[str, str] = {
    "agreement": "{w} * {base} + {signal}",
    "confirmation": "{base} * {signal}",
    # Time-series residualization against the base. The residual keeps only the
    # part of the new signal the base cannot explain, which is the cheapest
    # available proxy for the cross-sectional orthogonalization operators that
    # this permission level cannot call.
    "residual": "rank(ts_regression({raw}, {base}, 250, rettype=0))",
    # Amplify the new signal only while the base is above its own mean.
    "switch": "if_else({base} > ts_mean({base}, 125), 2 * {signal}, {signal})",
}


def generate_hybrid_candidates(
    catalog: dict[str, Any] | None = None,
    max_fields_per_tag: int = 12,
    max_candidates: int = 300,
    base_expression: str = "rank(ts_rank(operating_income / cap, 150))",
    base_weight: int = 2,
    transforms: list[str] | None = None,
    relations: list[str] | None = None,
) -> list[dict[str, Any]]:
    catalog = catalog or load_catalog()
    fields = usable_fields(catalog, min_coverage=0.5, limit=100000)
    by_tag: dict[str, list[dict[str, Any]]] = {}
    for field in fields:
        for tag in field.get("semantic_tags", []):
            by_tag.setdefault(tag, []).append(field)
    selected: list[dict[str, Any]] = []
    seen_fields: set[str] = set()
    for tag in ("price", "analyst", "sentiment", "quality", "liquidity", "volatility", "option", "balance_sheet", "value"):
        for field in by_tag.get(tag, [])[:max_fields_per_tag]:
            if field["id"] in seen_fields:
                continue
            seen_fields.add(field["id"])
            selected.append(field)
    selected_transforms = list(transforms) if transforms else list(HYBRID_TRANSFORMS)
    unknown = [name for name in selected_transforms if name not in HYBRID_TRANSFORMS]
    if unknown:
        raise KeyError(f"unknown hybrid transforms: {unknown}")
    selected_relations = list(relations) if relations else list(HYBRID_RELATIONS)
    unknown = [name for name in selected_relations if name not in HYBRID_RELATIONS]
    if unknown:
        raise KeyError(f"unknown hybrid relations: {unknown}")
    candidates: list[dict[str, Any]] = []
    seen_expressions: set[str] = set()
    for field in selected:
        field_id = str(field["id"])
        for transform in selected_transforms:
            signal = HYBRID_TRANSFORMS[transform].format(x=field_id)
            for relation in selected_relations:
                if relation == "residual":
                    expression = HYBRID_RELATIONS[relation].format(raw=field_id, base=base_expression)
                else:
                    expression = HYBRID_RELATIONS[relation].format(
                        w=base_weight, base=base_expression, signal=signal
                    )
                if expression in seen_expressions:
                    continue
                seen_expressions.add(expression)
                candidates.append(
                    {
                        "family": f"hybrid_{field_id}_{transform}_{relation}",
                        "expression": expression,
                        "hypothesis": f"The new {field_id} mechanism adds independent information to the validated OEY trend.",
                        "rationale": f"Hybrid scan using semantic tags {', '.join(field.get('semantic_tags', []))} and base OEY trend.",
                        "scan": {
                            "field": field_id,
                            "transform": transform,
                            "relation": relation,
                            "base": base_expression,
                        },
                    }
                )
                if len(candidates) >= max_candidates:
                    return candidates
    return candidates



def write_scan(candidates: list[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"candidates": candidates}, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
