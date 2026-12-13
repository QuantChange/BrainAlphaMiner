"""Mechanism-level mutation: signal source x transform x relation.

Deterministic candidate generation, no LLM. The space has three axes:

* **signal source** - a curated economic mechanism, optionally extended with
  high-coverage fields from the BRAIN field catalog
* **transform** - how a single source is shaped over its own history
* **relation** - how two shaped signals are combined

Every candidate records its full ``mutation`` metadata so the lineage graph can
explain *why* an expression looks the way it does.

Numerical safety notes, from the platform documentation:

* ``divide`` raises on a zero denominator, so no relation divides two arbitrary
  signals. Ratio construction lives in ``scan.py``, where the denominators are
  a curated set of known-positive size fields.
* ``ts_regression`` residuals explode when the independent variable has near
  zero variance, so residual relations are always wrapped in ``rank``.
* ``ts_decay_linear`` is documented as a *mid-alpha* operator; it is applied to
  the raw signal, never to the final alpha (the backtest ``decay`` setting
  covers the latter).
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any, Callable

from alpha_agent.brain.fields import load_catalog, usable_fields
from alpha_agent.brain.operators import ACCESSIBLE_OPERATORS, RESTRICTED_OPERATORS

# Only fields observed as usable MATRIX fields in BRAIN are included here.
SIGNAL_SOURCES: dict[str, list[dict[str, str]]] = {
    "quality": [
        {"name": "return_equity", "expression": "return_equity", "mechanism": "capital efficiency"},
        {"name": "operating_roa", "expression": "operating_income / assets", "mechanism": "operating profitability"},
        {"name": "cashflow_roa", "expression": "cashflow_op / assets", "mechanism": "cash profitability"},
    ],
    "analyst": [
        {
            "name": "eps_estimate",
            "expression": "anl4_fs_detail_estimates_basic_qf_delay1_v4_nd_eps_mean",
            "mechanism": "analyst EPS expectation",
        },
        {
            "name": "netprofit_estimate",
            "expression": "anl4_fs_detail_estimates_advanced_af_nd_netprofit_mean",
            "mechanism": "analyst net-profit expectation",
        },
        {"name": "eps_revision_flag", "expression": "anl4_epsr_flag", "mechanism": "EPS revision direction"},
        {"name": "cashflow_revision_flag", "expression": "anl4_cfo_flag", "mechanism": "cash-flow revision direction"},
    ],
    "sentiment": [
        {"name": "sentiment", "expression": "scl12_sentiment", "mechanism": "news/social sentiment"},
        {"name": "fast_sentiment", "expression": "scl12_sentiment_fast_d1", "mechanism": "fast sentiment change"},
    ],
    "liquidity": [
        {"name": "relative_volume", "expression": "volume / adv20", "mechanism": "relative trading activity"},
    ],
    "volatility": [
        {"name": "historical_volatility", "expression": "historical_volatility_120", "mechanism": "realized volatility"},
    ],
}

WINDOWS = (60, 120, 250)

# --------------------------------------------------------------------------- #
# Transforms: shape one source over its own history.
# Every transform below is a distinct statistic after cross-sectional ranking,
# i.e. none is a positive rescaling of another.
# --------------------------------------------------------------------------- #
TRANSFORMS: dict[str, dict[str, str]] = {
    "level": {
        "template": "{x}",
        "description": "raw level, no time-series shaping",
    },
    "trend": {
        "template": "ts_rank({x}, {d})",
        "description": "position within the instrument's own history, outlier robust",
    },
    "change": {
        "template": "ts_delta({x}, {d})",
        "description": "absolute change over the window",
    },
    "smooth": {
        "template": "ts_mean({x}, {d})",
        "description": "equal-weighted average, removes daily noise",
    },
    "decay": {
        "template": "ts_decay_linear({x}, {d})",
        "description": "linearly weighted average, recent observations weigh more",
    },
    "zscore": {
        "template": "ts_zscore({x}, {d})",
        "description": "deviation from own mean in standard-deviation units",
    },
    "avdiff": {
        "template": "ts_av_diff({x}, {d})",
        "description": "deviation from own mean, NaN-robust and mean centred",
    },
    "scale": {
        "template": "ts_scale({x}, {d})",
        "description": "min-max position in the window, sensitive to extremes",
    },
    "quantile": {
        "template": "ts_quantile({x}, {d})",
        "description": "time-series rank mapped through a gaussian inverse CDF",
    },
    "argmax": {
        "template": "ts_arg_max({x}, {d})",
        "description": "days since the window maximum, a recency measure",
    },
    "vol": {
        "template": "ts_std_dev({x}, {d})",
        "description": "dispersion over the window",
    },
    # Restricted at this account's permission level. Kept so a consultant
    # account can enable them by flipping the accessibility flag in
    # operators.py; they are filtered out of generation until then.
    "decay_exp": {
        "template": "ts_decay_exp_window({x}, {d}, factor=0.7)",
        "description": "exponentially weighted average, faster adaptation than linear decay",
        "restricted": True,
    },
    "returns": {
        "template": "ts_returns({x}, {d})",
        "description": "relative change rate rather than absolute change",
        "restricted": True,
    },
    "skew": {
        "template": "ts_skewness({x}, {d})",
        "description": "asymmetry of the distribution, negative means left tail risk",
        "restricted": True,
    },
    "kurt": {
        "template": "ts_kurtosis({x}, {d})",
        "description": "tail thickness, high values mean frequent extremes",
        "restricted": True,
    },
}


# --------------------------------------------------------------------------- #
# Relations: combine two shaped signals.
#
# ``family`` drives stratified generation so every structural idea survives the
# candidate cap. ``symmetric`` marks relations whose result does not depend on
# the left/right ordering, so unordered source pairs are enough for them.
# --------------------------------------------------------------------------- #
RelationBuilder = Callable[[str, str, str, str, int, int], str]


def _rank(expression: str) -> str:
    return f"rank({expression})"


def _combine_agreement(left: str, right: str, *_rest: Any) -> str:
    return f"{_rank(left)} + {_rank(right)}"


def _combine_confirmation(left: str, right: str, *_rest: Any) -> str:
    return f"{_rank(left)} * {_rank(right)}"


def _combine_spread(left: str, right: str, *_rest: Any) -> str:
    return f"{_rank(left)} - {_rank(right)}"


def _combine_weighted(left: str, right: str, *_rest: Any) -> str:
    return f"2 * {_rank(left)} + {_rank(right)}"


def _orth_cs_residual(left: str, right: str, *_rest: Any) -> str:
    return _rank(f"regression_neut({_rank(left)}, {_rank(right)})")


def _orth_cs_orthogonal(left: str, right: str, *_rest: Any) -> str:
    return _rank(f"vector_neut({_rank(left)}, {_rank(right)})")


def _orth_ts_residual(left: str, right: str, _lraw: str, _rraw: str, window: int, *_rest: Any) -> str:
    return _rank(f"ts_regression({left}, {right}, {window}, rettype=0)")


def _orth_ts_fitted(left: str, right: str, _lraw: str, _rraw: str, window: int, *_rest: Any) -> str:
    return _rank(f"ts_regression({left}, {right}, {window}, rettype=3)")


def _sens_ts_slope(left: str, right: str, _lraw: str, _rraw: str, window: int, *_rest: Any) -> str:
    return _rank(f"ts_regression({left}, {right}, {window}, rettype=2)")


def _sens_ts_r2(left: str, right: str, _lraw: str, _rraw: str, window: int, *_rest: Any) -> str:
    return _rank(f"ts_regression({left}, {right}, {window}, rettype=6)")


def _sens_ts_slope_se(left: str, right: str, _lraw: str, _rraw: str, window: int, *_rest: Any) -> str:
    return _rank(f"ts_regression({left}, {right}, {window}, rettype=8)")


def _inter_ts_corr(left: str, right: str, _lraw: str, _rraw: str, window: int, *_rest: Any) -> str:
    return _rank(f"ts_corr({left}, {right}, {window})")


def _inter_ts_cov(left: str, right: str, _lraw: str, _rraw: str, window: int, *_rest: Any) -> str:
    return _rank(f"ts_covariance({left}, {right}, {window})")


def _cond_switch_amp(left: str, right: str, lraw: str, _rraw: str, window: int, *_rest: Any) -> str:
    condition = f"{lraw} > ts_mean({lraw}, {window})"
    return f"if_else({condition}, 2 * {_rank(right)}, {_rank(right)})"


def _cond_switch_sign(left: str, right: str, lraw: str, _rraw: str, window: int, *_rest: Any) -> str:
    condition = f"{lraw} > ts_mean({lraw}, {window})"
    return f"if_else({condition}, {_rank(right)}, -{_rank(right)})"


def _cond_gate(left: str, right: str, lraw: str, _rraw: str, window: int, *_rest: Any) -> str:
    condition = f"{lraw} > ts_mean({lraw}, {window})"
    return f"trade_when({condition}, {_rank(right)}, -1)"


def _cond_hold(left: str, right: str, lraw: str, _rraw: str, _window: int, *_rest: Any) -> str:
    return f"keep({_rank(right)}, {lraw}, 5)"


def _stab_hump(left: str, right: str, *_rest: Any) -> str:
    # hump takes exactly one positional argument; the threshold is a keyword.
    return f"hump({_rank(left)} + {_rank(right)}, hump=0.01)"


def _stab_clamp(left: str, right: str, *_rest: Any) -> str:
    return f"clamp({_rank(left)} + {_rank(right)}, lower=-0.9, upper=0.9)"


def _stab_winsor(left: str, right: str, *_rest: Any) -> str:
    return f"winsorize({_rank(left)} + {_rank(right)}, std=3)"



RELATIONS: dict[str, dict[str, Any]] = {
    # combine
    "agreement": {
        "family": "combine",
        "builder": _combine_agreement,
        "symmetric": True,
        "mechanism": "two independent mechanisms should agree",
    },
    "confirmation": {
        "family": "combine",
        "builder": _combine_confirmation,
        "symmetric": True,
        "mechanism": "both mechanisms must be strong before taking a position",
    },
    "spread": {
        "family": "combine",
        "builder": _combine_spread,
        "symmetric": False,
        "mechanism": "relative improvement of the left mechanism over the right",
    },
    "weighted": {
        "family": "combine",
        "builder": _combine_weighted,
        "symmetric": False,
        "mechanism": "a primary mechanism with a secondary confirming overlay",
    },
    # orthogonalize
    "cs_residual": {
        "family": "orthogonalize",
        "builder": _orth_cs_residual,
        "symmetric": False,
        "mechanism": "cross-sectional regression residual, removes what the right signal explains",
        "restricted": True,
    },
    "cs_orthogonal": {
        "family": "orthogonalize",
        "builder": _orth_cs_orthogonal,
        "symmetric": False,
        "mechanism": "cross-sectional projection rejection, makes the signal orthogonal to the right signal",
        "restricted": True,
    },
    "ts_residual": {
        "family": "orthogonalize",
        "builder": _orth_ts_residual,
        "symmetric": False,
        "mechanism": "time-series regression residual against the right signal",
    },
    "ts_fitted": {
        "family": "orthogonalize",
        "builder": _orth_ts_fitted,
        "symmetric": False,
        "mechanism": "denoised left signal, the part the right signal explains",
    },
    # sensitivity
    "ts_slope": {
        "family": "sensitivity",
        "builder": _sens_ts_slope,
        "symmetric": False,
        "mechanism": "elasticity of the left signal with respect to the right signal",
    },
    "ts_r2": {
        "family": "sensitivity",
        "builder": _sens_ts_r2,
        "symmetric": False,
        "mechanism": "stability of the relationship between the two signals",
    },
    "ts_slope_se": {
        "family": "sensitivity",
        "builder": _sens_ts_slope_se,
        "symmetric": False,
        "mechanism": "uncertainty of the estimated elasticity",
    },
    # interaction
    "ts_corr": {
        "family": "interaction",
        "builder": _inter_ts_corr,
        "symmetric": True,
        "mechanism": "how synchronised the two mechanisms are over time",
    },
    "ts_cov": {
        "family": "interaction",
        "builder": _inter_ts_cov,
        "symmetric": True,
        "mechanism": "co-movement magnitude, scale sensitive unlike correlation",
    },
    # condition
    "switch_amp": {
        "family": "condition",
        "builder": _cond_switch_amp,
        "symmetric": False,
        "mechanism": "amplify the right signal while the left signal is above its own mean",
    },
    "switch_sign": {
        "family": "condition",
        "builder": _cond_switch_sign,
        "symmetric": False,
        "mechanism": "flip the right signal's sign depending on the left signal's regime",
    },
    "gate": {
        "family": "condition",
        "builder": _cond_gate,
        "symmetric": False,
        "mechanism": "only update the position when the left signal triggers, hold otherwise",
    },
    "hold": {
        "family": "condition",
        "builder": _cond_hold,
        "symmetric": False,
        "mechanism": "hold the right signal for a fixed period after the left signal changes",
        "restricted": True,
    },
    # stabilize
    "hump": {
        "family": "stabilize",
        "builder": _stab_hump,
        "symmetric": True,
        "mechanism": "limit the magnitude of daily changes to reduce turnover",
    },
    "clamp": {
        "family": "stabilize",
        "builder": _stab_clamp,
        "symmetric": True,
        "mechanism": "bound the combined signal to limit extreme weights",
        "restricted": True,
    },
    "winsor": {
        "family": "stabilize",
        "builder": _stab_winsor,
        "symmetric": True,
        "mechanism": "pull cross-sectional outliers in toward the mean",
    },
}

# Deterministic family order. Round-robin over this list is what guarantees a
# structurally diverse candidate set even when max_candidates is small.
FAMILY_ORDER: tuple[str, ...] = (
    "combine",
    "orthogonalize",
    "sensitivity",
    "interaction",
    "condition",
    "stabilize",
)

# Co-prime strides for stride sampling, resolved against the actual axis length
# at generation time so the walk visits every element rather than a coset.
PAIR_STRIDE = 11
TRANSFORM_STRIDE = 7
WINDOW_STRIDE = 2


def _coprime_stride(length: int, preferred: int) -> int:
    """Smallest stride >= preferred that is coprime with ``length``."""
    if length <= 1:
        return 1
    stride = max(1, preferred)
    while True:
        if _gcd(stride, length) == 1:
            return stride
        stride += 1


def _gcd(left: int, right: int) -> int:
    while right:
        left, right = right, left % right
    return left


def _interleaved_relation_order(relations: list[str]) -> list[str]:
    """Order relations so consecutive draws come from different families.

    Without this, a small candidate budget would be spent entirely on the first
    family and the later ones would never be reached.
    """
    by_family: dict[str, list[str]] = {}
    for name in relations:
        by_family.setdefault(RELATIONS[name]["family"], []).append(name)
    families = [family for family in FAMILY_ORDER if family in by_family]
    families += [family for family in by_family if family not in families]
    order: list[str] = []
    cursors = {family: 0 for family in families}
    remaining = sum(len(names) for names in by_family.values())
    while remaining:
        for family in families:
            names = by_family[family]
            cursor = cursors[family]
            if cursor >= len(names):
                continue
            order.append(names[cursor])
            cursors[family] = cursor + 1
            remaining -= 1
    return order



def _signal(source: dict[str, str], transform: str, window: int) -> str:
    spec = TRANSFORMS.get(transform)
    if spec is None:
        raise KeyError(f"unknown transform: {transform}")
    return spec["template"].format(x=source["expression"], d=window)


def _candidate(
    left: dict[str, str],
    right: dict[str, str],
    left_transform: str,
    right_transform: str,
    left_window: int,
    right_window: int,
    relation: str,
) -> dict[str, Any]:
    spec = RELATIONS[relation]
    left_signal = _signal(left, left_transform, left_window)
    right_signal = _signal(right, right_transform, right_window)
    expression = spec["builder"](
        left_signal,
        right_signal,
        left["expression"],
        right["expression"],
        min(left_window, right_window),
    )
    return {
        "family": f"mutation_{left['name']}_{right['name']}_{relation}",
        "expression": expression,
        "hypothesis": (
            f"The {left['mechanism']} and {right['mechanism']} mechanisms contain complementary information; "
            f"the {relation} construction ({spec['mechanism']}) should reduce false signals and improve "
            "out-of-sample stability."
        ),
        "rationale": spec["mechanism"],
        "mutation": {
            "left_source": left["name"],
            "right_source": right["name"],
            "left_transform": left_transform,
            "right_transform": right_transform,
            "left_window": left_window,
            "right_window": right_window,
            "relation": relation,
            "relation_family": spec["family"],
            "symmetric": spec["symmetric"],
        },
    }


def catalog_sources(catalog: dict[str, Any] | None = None, per_tag: int = 2) -> list[dict[str, str]]:
    catalog = catalog or load_catalog()
    sources: list[dict[str, str]] = []
    for tag in ("price", "analyst", "sentiment", "quality", "liquidity", "volatility", "option", "balance_sheet", "value"):
        for field in usable_fields(catalog, min_coverage=0.5, tags=[tag], limit=per_tag):
            sources.append(
                {
                    "name": str(field["id"]),
                    "expression": str(field["id"]),
                    "mechanism": f"{tag} field: {field.get('description', '')[:80]}",
                }
            )
    return sources


def _all_sources(catalog: dict[str, Any] | None) -> list[dict[str, str]]:
    sources = [source for group in SIGNAL_SOURCES.values() for source in group]
    if catalog is not None:
        sources.extend(catalog_sources(catalog))
    seen: set[str] = set()
    unique: list[dict[str, str]] = []
    for source in sources:
        if source["name"] in seen:
            continue
        seen.add(source["name"])
        unique.append(source)
    return unique


def _ordered_pairs(sources: list[dict[str, str]]) -> list[tuple[dict[str, str], dict[str, str]]]:
    return [
        (left, right)
        for left, right in itertools.permutations(sources, 2)
        if left["name"] != right["name"]
    ]


def _transform_combos() -> list[tuple[str, str]]:
    names = list(TRANSFORMS)
    return list(itertools.product(names, names))


def generate_mechanism_mutations(
    max_candidates: int = 24,
    catalog: dict[str, Any] | None = None,
    relations: list[str] | None = None,
    transforms: list[str] | None = None,
    families: list[str] | None = None,
    include_restricted: bool = False,
) -> list[dict[str, Any]]:
    """Generate mechanism mutations with stratified coverage.

    The full cartesian product of sources x transforms x relations is far too
    large to enumerate, so candidates are drawn by stride sampling and then
    interleaved across relation families. Both steps are deterministic: the
    same arguments always produce the same candidate list, which keeps the
    search reproducible and auditable.

    ``relations`` / ``transforms`` / ``families`` restrict the space; omitting
    them uses everything the account can actually simulate. Restricted
    relations and transforms are skipped unless ``include_restricted`` is set,
    because they reference operators this permission level cannot call.
    """
    if max_candidates <= 0:
        return []
    sources = _all_sources(catalog)
    pairs = _ordered_pairs(sources)
    if not pairs:
        return []

    selected_transforms = list(transforms) if transforms else list(TRANSFORMS)
    unknown_transforms = [name for name in selected_transforms if name not in TRANSFORMS]
    if unknown_transforms:
        raise KeyError(f"unknown transforms: {unknown_transforms}")
    if not include_restricted:
        selected_transforms = [
            name for name in selected_transforms if not TRANSFORMS[name].get("restricted")
        ]
    combos = [
        (left, right)
        for left, right in itertools.product(selected_transforms, selected_transforms)
    ]
    if not combos:
        return []

    selected_relations = list(relations) if relations else list(RELATIONS)
    if families:
        allowed = set(families)
        selected_relations = [
            name for name in selected_relations if RELATIONS.get(name, {}).get("family") in allowed
        ]
    unknown_relations = [name for name in selected_relations if name not in RELATIONS]
    if unknown_relations:
        raise KeyError(f"unknown relations: {unknown_relations}")
    if not include_restricted:
        selected_relations = [
            name for name in selected_relations if not RELATIONS[name].get("restricted")
        ]
    if not selected_relations:
        return []

    order = _interleaved_relation_order(selected_relations)
    pair_stride = _coprime_stride(len(pairs), PAIR_STRIDE)
    transform_stride = _coprime_stride(len(combos), TRANSFORM_STRIDE)

    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    # One global walk: relation cycles round-robin, pair and transform axes
    # advance by co-prime strides so both are covered end to end. The step cap
    # bounds the work when deduplication keeps rejecting draws.
    step_cap = max_candidates * 40 + 200
    for step in range(step_cap):
        if len(results) >= max_candidates:
            break
        relation = order[step % len(order)]
        left, right = pairs[(step * pair_stride) % len(pairs)]
        left_transform, right_transform = combos[(step * transform_stride) % len(combos)]
        left_window = WINDOWS[step % len(WINDOWS)]
        right_window = WINDOWS[(step + WINDOW_STRIDE) % len(WINDOWS)]
        candidate = _candidate(
            left,
            right,
            left_transform,
            right_transform,
            left_window,
            right_window,
            relation,
        )
        expression = candidate["expression"]
        if expression in seen:
            continue
        seen.add(expression)
        results.append(candidate)
    return results



def relation_catalog(include_restricted: bool = False) -> dict[str, Any]:
    """Describe the relation and transform space, for prompts and diagnostics."""
    families: dict[str, list[str]] = {}
    relations: dict[str, Any] = {}
    for name, spec in RELATIONS.items():
        if spec.get("restricted") and not include_restricted:
            continue
        families.setdefault(spec["family"], []).append(name)
        relations[name] = {
            "family": spec["family"],
            "symmetric": spec["symmetric"],
            "mechanism": spec["mechanism"],
            "restricted": bool(spec.get("restricted")),
        }
    transforms = {
        name: {"description": spec["description"], "restricted": bool(spec.get("restricted"))}
        for name, spec in sorted(TRANSFORMS.items())
        if include_restricted or not spec.get("restricted")
    }
    return {
        "relations": dict(sorted(relations.items())),
        "families": {key: sorted(value) for key, value in sorted(families.items())},
        "transforms": transforms,
        "windows": list(WINDOWS),
        "restricted_operators": sorted(RESTRICTED_OPERATORS),
    }



def write_mutations(candidates: list[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"candidates": candidates}, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
