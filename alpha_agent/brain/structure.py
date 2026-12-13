"""Deterministic structural tagging of BRAIN expressions.

Success memory is only trustworthy if "what worked" is expressed in canonical,
mechanical terms rather than free-form family labels. This module extracts a
structural fingerprint from an expression without any LLM involvement, so the
same expression always produces the same tags.

The fingerprint deliberately records *shape* rather than content: which
grouping construct neutralises the signal, whether NaNs are filled, which
transform classes appear, which semantic field families are involved. Two
expressions that differ only in a lookback window share a fingerprint; two that
neutralise against different groups do not.
"""

from __future__ import annotations

import re
from typing import Any

from alpha_agent.brain import operators as brain_operators
from alpha_agent.brain import verifier as brain_verifier
from alpha_agent.brain.fields import load_catalog

GROUP_ARGUMENT_POSITION = brain_operators.GROUP_ARGUMENT_POSITION
KNOWN_OPERATORS = brain_operators.KNOWN_OPERATORS
RESTRICTED_OPERATORS = brain_operators.RESTRICTED_OPERATORS
_iter_calls = brain_verifier._iter_calls
_local_variables = brain_verifier._local_variables
_split_arguments = brain_verifier._split_arguments

IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
NAN_FILL_RE = re.compile(r"if_else\s*\(\s*is_nan\s*\(", re.IGNORECASE)
BUCKET_RE = re.compile(r"\bbucket\s*\(")

# Grouping constructs that carry a distinct economic meaning. Anything else is
# reported verbatim so new constructs stay visible.
KNOWN_GROUPINGS = frozenset(
    {
        "subindustry",
        "industry",
        "sector",
        "market",
        "country",
        "exchange",
        "vol_group",
        "cap_group",
        "asset_group",
    }
)

# Transform classes, so a fingerprint can say "trend" instead of listing every
# ts_rank window separately.
TRANSFORM_CLASSES: dict[str, str] = {
    "ts_rank": "trend",
    "ts_quantile": "trend",
    "ts_scale": "trend",
    "ts_delta": "change",
    "ts_returns": "change",
    "ts_av_diff": "deviation",
    "ts_zscore": "deviation",
    "ts_mean": "smooth",
    "ts_decay_linear": "smooth",
    "ts_decay_exp_window": "smooth",
    "ts_std_dev": "dispersion",
    "ts_skewness": "shape",
    "ts_kurtosis": "shape",
    "ts_arg_max": "recency",
    "ts_arg_min": "recency",
    "ts_corr": "interaction",
    "ts_covariance": "interaction",
    "ts_regression": "regression",
    "ts_product": "compounding",
    "ts_sum": "accumulation",
}


def _fields_and_operators(expression: str) -> tuple[set[str], set[str]]:
    """Split identifiers into data fields and operators, ignoring locals."""
    locals_ = _local_variables(expression)
    operators: set[str] = set()
    keyword_names: set[str] = set()
    for name, arguments in _iter_calls(expression):
        operators.add(name)
        _positional, keyword = _split_arguments(arguments)
        keyword_names.update(keyword)
    fields = {
        token
        for token in IDENT_RE.findall(expression)
        if token not in operators
        and token not in locals_
        and token not in keyword_names
        and token not in KNOWN_OPERATORS
        and not token.startswith("ts_")
    }
    return fields, operators


def _groupings(expression: str) -> set[str]:
    """Group arguments passed to group_* operators."""
    found: set[str] = set()
    for name, arguments in _iter_calls(expression):
        position = GROUP_ARGUMENT_POSITION.get(name)
        if position is None:
            continue
        positional, _keyword = _split_arguments(arguments)
        if position < len(positional):
            found.add(positional[position])
    return found


def _field_tags(fields: set[str], catalog: dict[str, Any] | None) -> dict[str, list[str]]:
    catalog = catalog if catalog is not None else load_catalog()
    by_id = {
        str(field.get("id")): field
        for field in catalog.get("fields", [])
        if isinstance(field, dict) and field.get("id")
    }
    result: dict[str, list[str]] = {}
    for name in sorted(fields):
        field = by_id.get(name)
        if field is None:
            result[name] = ["unknown"]
        else:
            result[name] = sorted(str(tag) for tag in (field.get("semantic_tags") or ["other"]))
    return result


def analyze_structure(expression: str, catalog: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a canonical structural fingerprint for one expression."""
    expression = str(expression or "")
    fields, operators = _fields_and_operators(expression)
    groupings = _groupings(expression)
    tags = _field_tags(fields, catalog)
    transform_classes = sorted(
        {TRANSFORM_CLASSES[op] for op in operators if op in TRANSFORM_CLASSES}
    )
    return {
        "operators": sorted(operators),
        "fields": sorted(fields),
        "field_tags": tags,
        "semantic_tags": sorted({tag for values in tags.values() for tag in values}),
        "groupings": sorted(groupings),
        "known_groupings": sorted(g for g in groupings if g in KNOWN_GROUPINGS),
        "nan_fill": bool(NAN_FILL_RE.search(expression)),
        "multi_statement": ";" in expression,
        "has_bucket": bool(BUCKET_RE.search(expression)),
        "transform_classes": transform_classes,
        "restricted_operators": sorted(operators & RESTRICTED_OPERATORS),
        "unknown_operators": sorted(operators - KNOWN_OPERATORS),
    }


def structural_signature(analysis: dict[str, Any]) -> str:
    """Coarse, comparable signature for grouping structurally similar alphas.

    Deliberately excludes field names and window lengths so that a family stays
    recognisable across parameter changes, while grouping choices and NaN
    handling stay visible because those are what actually moved the needle.

    This is the *shape* signature. It is not sufficient on its own for
    saturation: two alphas with different transform classes but the same signal
    fields still correlate above 0.9, which is what ``field_signature`` is for.
    """
    groupings = ",".join(analysis.get("known_groupings") or []) or "none"
    transforms = ",".join(analysis.get("transform_classes") or []) or "none"
    tags = ",".join(analysis.get("semantic_tags") or []) or "none"
    return (
        f"group={groupings}"
        f"|nanfill={int(bool(analysis.get('nan_fill')))}"
        f"|multi={int(bool(analysis.get('multi_statement')))}"
        f"|xf={transforms}"
        f"|tags={tags}"
    )


def field_signature(analysis: dict[str, Any]) -> str:
    """Signature over the actual signal fields, independent of transform.

    Saturation is driven by shared signal terms, not by how those terms are
    shaped. Two alphas that both use an implied-volatility skew and ROE will
    correlate above 0.9 whether the ROE leg is a trend, a deviation or a
    smoothed level, so they belong to the same field family and cannot both be
    submitted.
    """
    fields = ",".join(analysis.get("fields") or []) or "none"
    return f"fields={fields}"
