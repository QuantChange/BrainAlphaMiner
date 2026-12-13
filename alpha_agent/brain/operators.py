"""Authoritative BRAIN Fast Expression operator catalog.

Sourced from the platform's own ``GET /operators`` endpoint (66 operators) plus
operators that are documented and callable but omitted from that listing
(verified individually against ``GET /operators/{name}``).

Accessibility
-------------
Being documented is not the same as being usable. A live probe on 2026-12-05
submitted one simulation per operator and found a clean rule:

* every operator **present in the ``GET /operators`` listing** simulated fine;
* every operator **absent from the listing** failed with
  ``Attempted to use inaccessible or unknown operator "<name>"``.

The absent set is ``regression_neut``, ``vector_neut``, ``ts_returns``,
``ts_skewness``, ``ts_kurtosis``, ``ts_decay_exp_window``, ``clamp``,
``truncate``, ``keep``, ``tanh``, ``fraction``, ``nan_mask`` and ``replace``.
They exist and are documented, but this account cannot call them. They are kept
in the catalog with ``accessible=False`` so a consultant-level account can turn
them on, but the verifier rejects them and the generator never emits them.

Two further facts matter for the rest of the system:

* Operators that do **not** exist must never reach a simulation. An earlier
  hand-curated list contained ``ts_cov``, ``ts_ir``, ``ts_min``, ``ts_max`` and
  ``ts_median``; all five return 404 and are absent from the platform listing.
  BRAIN's real name for the covariance operator is ``ts_covariance``, and
  ``ts_min``/``ts_max`` only exist as notation inside the ``ts_scale`` docs.
* ``hump`` accepts exactly one positional argument; the threshold is the
  ``hump=`` keyword, so ``hump(x, 0.01)`` fails with an arity error.

Refresh when BRAIN changes its operator set: call ``GET /operators`` and
``GET /operators/{name}`` from a logged-in browser session, then update
``OPERATOR_SPECS``. Re-run the accessibility probe before trusting a new
operator, because the listing and the documentation are each incomplete in
different ways.
"""

from __future__ import annotations

from typing import Any

# name -> (category, definition, min_positional, max_positional or None, accessible)
# Arity counts positional arguments only; keyword arguments with defaults
# (lag, rettype, factor, dense, std, ...) are not counted.
OPERATOR_SPECS: dict[str, tuple[str, str, int, int | None, bool]] = {
    # --- Arithmetic ---------------------------------------------------------
    "add": ("Arithmetic", "add(x, y, filter=false)", 2, None, True),
    "subtract": ("Arithmetic", "subtract(x, y, filter=false)", 2, None, True),
    "multiply": ("Arithmetic", "multiply(x, y, ..., filter=false)", 2, None, True),
    "divide": ("Arithmetic", "divide(x, y)", 2, 2, True),
    "power": ("Arithmetic", "power(x, y)", 2, 2, True),
    "signed_power": ("Arithmetic", "signed_power(x, y)", 2, 2, True),
    "sqrt": ("Arithmetic", "sqrt(x)", 1, 1, True),
    "log": ("Arithmetic", "log(x)", 1, 1, True),
    "abs": ("Arithmetic", "abs(x)", 1, 1, True),
    "sign": ("Arithmetic", "sign(x)", 1, 1, True),
    "reverse": ("Arithmetic", "reverse(x)", 1, 1, True),
    "inverse": ("Arithmetic", "inverse(x)", 1, 1, True),
    "min": ("Arithmetic", "min(x, y, ...)", 2, None, True),
    "max": ("Arithmetic", "max(x, y, ...)", 2, None, True),
    "fraction": ("Arithmetic", "fraction(x)", 1, 1, False),
    "tanh": ("Arithmetic", "tanh(x)", 1, 1, False),
    "densify": ("Arithmetic", "densify(x)", 1, 1, True),
    "nan_mask": ("Arithmetic", "nan_mask(x, y)", 2, 2, False),
    "replace": ("Arithmetic", "replace(x, target=..., dest=...)", 1, 1, False),
    # --- Logical ------------------------------------------------------------
    "and": ("Logical", "and(input1, input2)", 2, 2, True),
    "or": ("Logical", "or(input1, input2)", 2, 2, True),
    "not": ("Logical", "not(x)", 1, 1, True),
    "equal": ("Logical", "input1 == input2", 2, 2, True),
    "not_equal": ("Logical", "input1 != input2", 2, 2, True),
    "greater": ("Logical", "input1 > input2", 2, 2, True),
    "greater_equal": ("Logical", "input1 >= input2", 2, 2, True),
    "less": ("Logical", "input1 < input2", 2, 2, True),
    "less_equal": ("Logical", "input1 <= input2", 2, 2, True),
    "is_nan": ("Logical", "is_nan(input)", 1, 1, True),
    "if_else": ("Logical", "if_else(condition, expr_true, expr_false)", 3, 3, True),
    # --- Time Series --------------------------------------------------------
    "ts_sum": ("Time Series", "ts_sum(x, d)", 2, 2, True),
    "ts_mean": ("Time Series", "ts_mean(x, d)", 2, 2, True),
    "ts_std_dev": ("Time Series", "ts_std_dev(x, d)", 2, 2, True),
    "ts_zscore": ("Time Series", "ts_zscore(x, d)", 2, 2, True),
    "ts_rank": ("Time Series", "ts_rank(x, d, constant=0)", 2, 3, True),
    "ts_scale": ("Time Series", "ts_scale(x, d, constant=0)", 2, 3, True),
    "ts_quantile": ("Time Series", 'ts_quantile(x, d, driver="gaussian")', 2, 3, True),
    "ts_delay": ("Time Series", "ts_delay(x, d)", 2, 2, True),
    "ts_delta": ("Time Series", "ts_delta(x, d)", 2, 2, True),
    "ts_returns": ("Time Series", "ts_returns(x, d, mode=1)", 2, 3, False),
    "ts_av_diff": ("Time Series", "ts_av_diff(x, d)", 2, 2, True),
    "ts_product": ("Time Series", "ts_product(x, d)", 2, 2, True),
    "ts_arg_min": ("Time Series", "ts_arg_min(x, d)", 2, 2, True),
    "ts_arg_max": ("Time Series", "ts_arg_max(x, d)", 2, 2, True),
    "ts_corr": ("Time Series", "ts_corr(x, y, d)", 3, 3, True),
    "ts_covariance": ("Time Series", "ts_covariance(y, x, d)", 3, 3, True),
    "ts_regression": ("Time Series", "ts_regression(y, x, d, lag=0, rettype=0)", 3, 5, True),
    "ts_decay_linear": ("Time Series", "ts_decay_linear(x, d, dense=false)", 2, 3, True),
    "ts_decay_exp_window": ("Time Series", "ts_decay_exp_window(x, d, factor=1.0, nan=True)", 2, 4, False),
    "ts_skewness": ("Time Series", "ts_skewness(x, d)", 2, 2, False),
    "ts_kurtosis": ("Time Series", "ts_kurtosis(x, d)", 2, 2, False),
    "ts_count_nans": ("Time Series", "ts_count_nans(x, d)", 2, 2, True),
    "ts_backfill": ("Time Series", "ts_backfill(x, lookback=d, k=1)", 2, 3, True),
    "ts_step": ("Time Series", "ts_step(1)", 1, 1, True),
    "kth_element": ("Time Series", 'kth_element(x, d, k, ignore="NaN")', 3, 4, True),
    "last_diff_value": ("Time Series", "last_diff_value(x, d)", 2, 2, True),
    "days_from_last_change": ("Time Series", "days_from_last_change(x)", 1, 1, True),
    # hump takes exactly one positional argument; the threshold is a keyword.
    "hump": ("Time Series", "hump(x, hump=0.01)", 1, 1, True),
    "keep": ("Time Series", "keep(x, f, period=5)", 2, 3, False),
    # --- Cross Sectional ----------------------------------------------------
    "rank": ("Cross Sectional", "rank(x, rate=2)", 1, 2, True),
    "zscore": ("Cross Sectional", "zscore(x)", 1, 1, True),
    "normalize": ("Cross Sectional", "normalize(x, useStd=false, limit=0.0)", 1, 3, True),
    "quantile": ("Cross Sectional", "quantile(x, driver=gaussian, sigma=1.0)", 1, 3, True),
    "scale": ("Cross Sectional", "scale(x, scale=1, longscale=1, shortscale=1)", 1, 4, True),
    "winsorize": ("Cross Sectional", "winsorize(x, std=4)", 1, 2, True),
    "clamp": ("Cross Sectional", 'clamp(x, lower=0, upper=0, inverse=False, mask="")', 1, 5, False),
    "truncate": ("Cross Sectional", "truncate(x, maxPercent=0.01)", 1, 2, False),
    "vector_neut": ("Cross Sectional", "vector_neut(x, y)", 2, 2, False),
    "regression_neut": ("Cross Sectional", "regression_neut(Y, X)", 2, 2, False),
    # --- Vector -------------------------------------------------------------
    "vec_sum": ("Vector", "vec_sum(x)", 1, 1, True),
    "vec_avg": ("Vector", "vec_avg(x)", 1, 1, True),
    # --- Transformational ---------------------------------------------------
    "bucket": ("Transformational", 'bucket(rank(x), range="0,1,0.1", skipBoth=False, NaNGroup=False)', 1, 4, True),
    "trade_when": ("Transformational", "trade_when(trigger, alpha, exit)", 3, 3, True),
    # --- Group --------------------------------------------------------------
    "group_neutralize": ("Group", "group_neutralize(x, group)", 2, 2, True),
    "group_rank": ("Group", "group_rank(x, group)", 2, 2, True),
    "group_zscore": ("Group", "group_zscore(x, group)", 2, 2, True),
    "group_scale": ("Group", "group_scale(x, group)", 2, 2, True),
    "group_mean": ("Group", "group_mean(x, weight, group)", 3, 3, True),
    "group_backfill": ("Group", "group_backfill(x, group, d, std=4.0)", 3, 4, True),
}

KNOWN_OPERATORS: frozenset[str] = frozenset(OPERATOR_SPECS)

ACCESSIBLE_OPERATORS: frozenset[str] = frozenset(
    name for name, spec in OPERATOR_SPECS.items() if spec[4]
)

RESTRICTED_OPERATORS: frozenset[str] = frozenset(
    name for name, spec in OPERATOR_SPECS.items() if not spec[4]
)

TS_OPERATORS: frozenset[str] = frozenset(
    name for name, spec in OPERATOR_SPECS.items() if spec[0] == "Time Series"
)

CROSS_SECTIONAL_OPERATORS: frozenset[str] = frozenset(
    name for name, spec in OPERATOR_SPECS.items() if spec[0] == "Cross Sectional"
)

# Valid ``rettype`` values for ts_regression, from the platform documentation.
TS_REGRESSION_RETTYPES: dict[int, str] = {
    0: "error term (residual)",
    1: "y-intercept (alpha)",
    2: "slope (beta)",
    3: "y-estimate (fitted value)",
    4: "sum of squares of error (SSE)",
    5: "sum of squares of total (SST)",
    6: "r-square",
    7: "mean square error (MSE)",
    8: "standard error of beta",
    9: "standard error of alpha",
}

# Keyword arguments the platform accepts, per operator. Used by the verifier to
# tell "unknown keyword" apart from "positional argument".
KEYWORD_ARGS: dict[str, frozenset[str]] = {
    "add": frozenset({"filter"}),
    "subtract": frozenset({"filter"}),
    "multiply": frozenset({"filter"}),
    "ts_rank": frozenset({"constant"}),
    "ts_scale": frozenset({"constant"}),
    "ts_quantile": frozenset({"driver"}),
    "ts_returns": frozenset({"mode"}),
    "ts_regression": frozenset({"lag", "rettype"}),
    "ts_decay_linear": frozenset({"dense"}),
    "ts_decay_exp_window": frozenset({"factor", "nan"}),
    "ts_backfill": frozenset({"lookback", "k"}),
    "kth_element": frozenset({"ignore"}),
    "hump": frozenset({"hump"}),
    "keep": frozenset({"period"}),
    "rank": frozenset({"rate"}),
    "normalize": frozenset({"useStd", "limit"}),
    "quantile": frozenset({"driver", "sigma"}),
    "scale": frozenset({"scale", "longscale", "shortscale"}),
    "winsorize": frozenset({"std"}),
    "clamp": frozenset({"lower", "upper", "inverse", "mask"}),
    "truncate": frozenset({"maxPercent"}),
    "bucket": frozenset({"range", "buckets", "skipBoth", "skipBegin", "skipEnd", "NaNGroup"}),
    "replace": frozenset({"target", "dest"}),
    "group_backfill": frozenset({"std"}),
}


def is_known_operator(name: str) -> bool:
    return name in OPERATOR_SPECS


def is_accessible(name: str) -> bool:
    return name in ACCESSIBLE_OPERATORS


# Positional index of the grouping argument for each group operator. A GROUP
# field is legitimate there, so the verifier must not demand MATRIX.
GROUP_ARGUMENT_POSITION: dict[str, int] = {
    "group_neutralize": 1,
    "group_rank": 1,
    "group_zscore": 1,
    "group_scale": 1,
    "group_backfill": 1,
    "group_mean": 2,
}


def arity(name: str) -> tuple[int, int | None] | None:
    """Return ``(min_positional, max_positional)`` or None when unknown."""
    spec = OPERATOR_SPECS.get(name)
    if spec is None:
        return None
    return spec[2], spec[3]


def category(name: str) -> str | None:
    spec = OPERATOR_SPECS.get(name)
    return spec[0] if spec else None


def definition(name: str) -> str | None:
    spec = OPERATOR_SPECS.get(name)
    return spec[1] if spec else None


def catalog() -> dict[str, Any]:
    """Return the catalog grouped by category, for prompts and diagnostics."""
    grouped: dict[str, list[str]] = {}
    for name, spec in OPERATOR_SPECS.items():
        grouped.setdefault(spec[0], []).append(name)
    return {
        "count": len(OPERATOR_SPECS),
        "accessible_count": len(ACCESSIBLE_OPERATORS),
        "restricted_count": len(RESTRICTED_OPERATORS),
        "restricted": sorted(RESTRICTED_OPERATORS),
        "categories": {key: sorted(value) for key, value in sorted(grouped.items())},
        "operators": {
            name: {
                "category": spec[0],
                "definition": spec[1],
                "min_args": spec[2],
                "max_args": spec[3],
                "accessible": spec[4],
            }
            for name, spec in sorted(OPERATOR_SPECS.items())
        },
    }
