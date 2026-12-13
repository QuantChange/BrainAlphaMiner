"""Success memory: structural induction over what actually worked.

The failure memory works because failures fall into a fixed taxonomy with
mapped repair actions. Success has no such taxonomy, so recording raw
expressions does not help the next round. This module inducts at the
*structural* level instead, using the deterministic fingerprint from
``structure.py``:

* **feature lift** - which structural choices (grouping construct, NaN
  handling, transform class, field family) raise the pass rate, the Sharpe, or
  lower the self-correlation
* **saturation** - which structural signatures are already occupied by
  submitted alphas, and how correlated the passing candidates within a
  signature are with each other. A signature can be individually excellent and
  still be exhausted, which no single-alpha metric can express.
* **negative knowledge** - structural choices that were tried across a
  parameter range and never produced a submittable alpha

Everything is derived from the registry, so past, present and future results
feed the same induction. Nothing here calls an LLM.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from alpha_agent.brain.fields import load_catalog
from alpha_agent.brain.hashing import BRAIN_ROOT
from alpha_agent.brain.statistics import daily_returns_from_pnl
from alpha_agent.brain.store import load_pnl
from alpha_agent.brain.structure import analyze_structure, field_signature, structural_signature

SUCCESS_MEMORY_PATH = BRAIN_ROOT / "success_memory.json"

# A signature is treated as saturated once this many submitted alphas occupy it
# or once its passing candidates correlate this strongly with each other.
SATURATED_ACTIVE_COUNT = 1
# Mutual correlation among candidates of one signature: above this, submitting
# one blocks the rest, so the signature has room for at most one alpha.
SATURATED_MUTUAL_CORR = 0.90
# Correlation against an already-submitted alpha. This is BRAIN's own
# SELF_CORRELATION limit, so anything above it cannot be submitted at all.
# It is also the check that catches a new transform over the same signal
# fields, which shape signatures miss.
SATURATED_ACTIVE_CORR = 0.70
MIN_FEATURE_SUPPORT = 5



def _check_value(alpha: dict[str, Any], name: str) -> float | None:
    for check in alpha.get("checks") or []:
        if str(check.get("name")) == name:
            value = check.get("value")
            try:
                return float(value)
            except (TypeError, ValueError):
                return None
    return None


def _passes_all_checks(alpha: dict[str, Any]) -> bool:
    checks = alpha.get("checks") or []
    return bool(checks) and not any(str(check.get("result", "")).upper() == "FAIL" for check in checks)


def _self_correlation(alpha: dict[str, Any]) -> float | None:
    for check in alpha.get("checks") or []:
        if str(check.get("name")) == "SELF_CORRELATION" and str(check.get("result", "")).upper() == "PASS":
            return _check_value(alpha, "SELF_CORRELATION")
    return None


def _metric(alpha: dict[str, Any], key: str) -> float | None:
    metrics = alpha.get("metrics") or {}
    value = metrics.get(key)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or math.isinf(number):
        return None
    return number


def _returns(alpha: dict[str, Any], pnl_root: Any) -> pd.Series:
    path = alpha.get("pnl_path")
    if not path:
        return pd.Series(dtype=float)
    try:
        rows = load_pnl(str(path), root=pnl_root)
    except (FileNotFoundError, OSError):
        return pd.Series(dtype=float)
    return daily_returns_from_pnl(rows, float(alpha.get("book_size") or 20_000_000.0))


def _feature_keys(analysis: dict[str, Any]) -> list[str]:
    """Flatten a fingerprint into individually testable structural features."""
    keys: list[str] = []
    for grouping in analysis.get("known_groupings") or []:
        keys.append(f"grouping={grouping}")
    if not analysis.get("known_groupings"):
        keys.append("grouping=none")
    keys.append(f"nan_fill={int(bool(analysis.get('nan_fill')))}")
    keys.append(f"multi_statement={int(bool(analysis.get('multi_statement')))}")
    keys.append(f"has_bucket={int(bool(analysis.get('has_bucket')))}")
    for transform in analysis.get("transform_classes") or []:
        keys.append(f"transform={transform}")
    for tag in analysis.get("semantic_tags") or []:
        keys.append(f"field_tag={tag}")
    return keys


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-feature statistics, keeping only supported features."""
    result: dict[str, Any] = {}
    for key, items in rows.items():
        n = len(items)
        if n < MIN_FEATURE_SUPPORT:
            continue
        sharpes = [item["sharpe"] for item in items if item["sharpe"] is not None]
        self_corrs = [item["self_corr"] for item in items if item["self_corr"] is not None]
        passing = [item for item in items if item["passes_all"]]
        active = [item for item in items if item["active"]]
        result[key] = {
            "n": n,
            "pass_rate": len(passing) / n,
            "n_passing": len(passing),
            "n_active": len(active),
            "mean_sharpe": sum(sharpes) / len(sharpes) if sharpes else None,
            "mean_self_corr": sum(self_corrs) / len(self_corrs) if self_corrs else None,
            "n_self_corr_known": len(self_corrs),
        }
    return result


def build_success_memory(
    registry: dict[str, Any],
    catalog: dict[str, Any] | None = None,
    pnl_root: Any = BRAIN_ROOT,
) -> dict[str, Any]:
    """Induct structural success knowledge from the whole registry."""
    catalog = catalog if catalog is not None else load_catalog()
    alphas = [alpha for alpha in registry.get("alphas", []) if isinstance(alpha, dict)]

    records: list[dict[str, Any]] = []
    feature_rows: dict[str, list[dict[str, Any]]] = {}
    signature_rows: dict[str, list[dict[str, Any]]] = {}
    signature_alphas: dict[str, list[str]] = {}

    for alpha in alphas:
        expression = str(alpha.get("expression") or "")
        if not expression:
            continue
        analysis = analyze_structure(expression, catalog)
        signature = structural_signature(analysis)
        record = {
            "id": str(alpha.get("id")),
            "signature": signature,
            "analysis": analysis,
            "sharpe": _metric(alpha, "sharpe"),
            "fitness": _metric(alpha, "fitness"),
            "self_corr": _self_correlation(alpha),
            "passes_all": _passes_all_checks(alpha),
            "active": str(alpha.get("status")) == "ACTIVE",
            "search_budget_id": alpha.get("search_budget_id"),
        }
        records.append(record)
        for key in _feature_keys(analysis):
            feature_rows.setdefault(key, []).append(record)
        signature_rows.setdefault(signature, []).append(record)
        signature_alphas.setdefault(signature, []).append(record["id"])

    feature_stats = _summarize(feature_rows)

    # Saturation needs cross-alpha correlation, which no single-alpha metric has.
    # It also needs to look *across* signatures: a signature that merely
    # reshapes the same signal fields is not a new family, so shape alone would
    # wrongly report room where there is none.
    returns_by_id: dict[str, pd.Series] = {}
    active_ids: list[str] = []
    for record in records:
        alpha = next((item for item in alphas if str(item.get("id")) == record["id"]), None)
        if alpha is None:
            continue
        series = _returns(alpha, pnl_root)
        if series.empty:
            continue
        returns_by_id[record["id"]] = series
        if record["active"]:
            active_ids.append(record["id"])

    def _max_corr_against_active(alpha_id: str) -> tuple[float | None, str | None]:
        if alpha_id not in returns_by_id or not active_ids:
            return None, None
        best: tuple[float | None, str | None] = (None, None)
        for other in active_ids:
            if other == alpha_id or other not in returns_by_id:
                continue
            frame = pd.concat(
                [returns_by_id[alpha_id].rename("a"), returns_by_id[other].rename("b")],
                axis=1,
            ).dropna(axis=0, how="any")
            if len(frame) < 30:
                continue
            value = abs(float(frame["a"].corr(frame["b"])))
            if value != value:
                continue
            if best[0] is None or value > best[0]:
                best = (value, other)
        return best

    signature_stats: dict[str, Any] = {}
    saturated: list[str] = []
    field_family_stats: dict[str, dict[str, Any]] = {}
    for signature, items in signature_rows.items():
        n = len(items)
        passing = [item for item in items if item["passes_all"]]
        active = [item for item in items if item["active"]]
        sharpes = [item["sharpe"] for item in items if item["sharpe"] is not None]
        self_corrs = [item["self_corr"] for item in items if item["self_corr"] is not None]
        ids = [item["id"] for item in passing if item["id"] in returns_by_id]
        mutual = None
        if len(ids) >= 2:
            frame = pd.DataFrame({i: returns_by_id[i] for i in ids}).dropna(axis=0, how="any")
            if frame.shape[0] >= 30 and frame.shape[1] >= 2:
                corr = frame.corr().abs()
                values = [
                    corr.iloc[i, j]
                    for i in range(corr.shape[0])
                    for j in range(i + 1, corr.shape[1])
                ]
                if values:
                    mutual = max(values)
        # Cross-signature check against every submitted alpha.
        worst_active: tuple[float | None, str | None] = (None, None)
        for item in passing:
            value, other = _max_corr_against_active(item["id"])
            if value is not None and (worst_active[0] is None or value > worst_active[0]):
                worst_active = (value, other)
        reasons: list[str] = []
        if len(active) >= SATURATED_ACTIVE_COUNT:
            reasons.append(f"{len(active)} submitted alpha(s) already occupy this signature")
        if mutual is not None and mutual >= SATURATED_MUTUAL_CORR:
            reasons.append(
                f"passing candidates correlate {mutual:.3f} with each other, so only one can be submitted"
            )
        if worst_active[0] is not None and worst_active[0] >= SATURATED_ACTIVE_CORR:
            reasons.append(
                f"passing candidates correlate {worst_active[0]:.3f} with submitted alpha "
                f"{worst_active[1]}, so the signal fields are already in the pool"
            )
        if reasons:
            saturated.append(signature)
        signature_stats[signature] = {
            "n": n,
            "n_passing": len(passing),
            "n_active": len(active),
            "pass_rate": len(passing) / n if n else 0.0,
            "mean_sharpe": sum(sharpes) / len(sharpes) if sharpes else None,
            "mean_self_corr": sum(self_corrs) / len(self_corrs) if self_corrs else None,
            "max_mutual_corr": mutual,
            "max_corr_vs_active": worst_active[0],
            "most_correlated_active": worst_active[1],
            "saturated": bool(reasons),
            "saturation_reasons": reasons,
            "alpha_ids": signature_alphas.get(signature, [])[:12],
        }

    # Field families cut across shape signatures, which is where the blind spot
    # was: a new transform over the same fields is not a new family.
    for signature, items in signature_rows.items():
        analysis = items[0]["analysis"]
        family = field_signature(analysis)
        stats = field_family_stats.setdefault(
            family,
            {
                "signatures": [],
                "n": 0,
                "n_passing": 0,
                "n_active": 0,
                "saturated_signatures": [],
            },
        )
        stats["signatures"].append(signature)
        stats["n"] += len(items)
        stats["n_passing"] += sum(1 for item in items if item["passes_all"])
        stats["n_active"] += sum(1 for item in items if item["active"])
        if signature in saturated:
            stats["saturated_signatures"].append(signature)

    for family, stats in field_family_stats.items():
        stats["saturated"] = bool(stats["saturated_signatures"])

    ranked_features = sorted(
        (
            (key, value)
            for key, value in feature_stats.items()
            if value["n"] >= MIN_FEATURE_SUPPORT
        ),
        key=lambda item: (-item[1]["pass_rate"], -item[1]["n"]),
    )

    promising = [
        {
            "signature": signature,
            "pass_rate": stats["pass_rate"],
            "n_passing": stats["n_passing"],
            "mean_sharpe": stats["mean_sharpe"],
            "mean_self_corr": stats["mean_self_corr"],
            "max_corr_vs_active": stats["max_corr_vs_active"],
            "saturated": stats["saturated"],
        }
        for signature, stats in signature_stats.items()
        if stats["n_passing"] > 0
    ]
    promising.sort(key=lambda item: (-item["n_passing"], -(item["mean_sharpe"] or 0.0)))

    return {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "n_alphas": len(records),
        "n_passing_all_checks": sum(1 for record in records if record["passes_all"]),
        "n_active": sum(1 for record in records if record["active"]),
        "n_self_corr_known": sum(1 for record in records if record["self_corr"] is not None),
        "feature_stats": feature_stats,
        "top_features_by_pass_rate": [
            {"feature": key, **value} for key, value in ranked_features[:25]
        ],
        "signature_stats": signature_stats,
        "field_family_stats": field_family_stats,
        "promising_signatures": promising[:20],
        "saturated_signatures": saturated,
        "distilled_rules": DISTILLED_RULES,
        "records": [
            {
                "id": record["id"],
                "signature": record["signature"],
                "sharpe": record["sharpe"],
                "self_corr": record["self_corr"],
                "passes_all": record["passes_all"],
                "active": record["active"],
                "search_budget_id": record["search_budget_id"],
            }
            for record in records
        ],
    }


# Conclusions that came out of full parameter sweeps rather than single runs.
# Each one cost real simulation budget to establish, so they are recorded
# explicitly instead of being rediscovered every session.
DISTILLED_RULES: list[dict[str, Any]] = [
    {
        "id": "nan_fill_fixes_concentration",
        "statement": (
            "Wrapping a sparse-data leg in if_else(is_nan(x), 0, x) resolves CONCENTRATED_WEIGHT. "
            "Without it, weights pile onto the few instruments that have data."
        ),
        "evidence": "12 repair attempts without the fill all failed; adding it turned 2 near-miss alphas into submissions.",
        "applies_to": ["CONCENTRATED_WEIGHT", "option fields", "sparse coverage"],
    },
    {
        "id": "grouping_choice_drives_self_correlation",
        "statement": (
            "Neutralising against subindustry instead of the volatility or size buckets the pool uses "
            "cuts self-correlation from about 0.92 to about 0.60."
        ),
        "evidence": "Same IV core and ROE overlay: vol_group/cap_group variants measured 0.89-1.00, subindustry variants 0.60-0.70.",
        "applies_to": ["SELF_CORRELATION", "group_neutralize"],
    },
    {
        "id": "parameter_tuning_does_not_decorrelate",
        "statement": (
            "Changing a window, an option tenor or a decay moves self-correlation by at most about 0.1. "
            "Only replacing a shared signal term moves it materially."
        ),
        "evidence": "IV tenor 30/60/90 and ROE transform variants all stayed above 0.95 mutual correlation.",
        "applies_to": ["SELF_CORRELATION", "robustness variants"],
    },
    {
        "id": "weight_tradeoff_has_no_feasible_region",
        "statement": (
            "Down-weighting a shared core against a weaker overlay traces a curve with no point that "
            "satisfies both Sharpe >= 1.25 and self-correlation <= 0.70."
        ),
        "evidence": "Weight sweep frontier reached Sharpe 1.35 at self-correlation 0.7497; the next step dropped Sharpe to 1.22.",
        "applies_to": ["SELF_CORRELATION", "LOW_SHARPE", "search strategy"],
    },
    {
        "id": "second_component_must_pass_sub_universe",
        "statement": (
            "An overlay that fails LOW_SUB_UNIVERSE_SHARPE cannot be rescued by settings. "
            "Only a small set of overlays clear that check, which constrains the choice heavily."
        ),
        "evidence": "Eight alternative overlays all failed with gaps of 0.32-0.52; only return_equity cleared it.",
        "applies_to": ["LOW_SUB_UNIVERSE_SHARPE", "hybrid construction"],
    },
    {
        "id": "analyst_overlay_carries_sub_universe",
        "statement": (
            "An analyst-estimate overlay gives far more sub-universe headroom than a quality overlay. "
            "Analyst coverage concentrates in large caps, which is exactly what the sub-universe test measures."
        ),
        "evidence": (
            "IV + ROE alone measured 0.72 against a 0.70 limit (0.02 headroom); adding the EPS estimate "
            "measured 0.69 against a 0.54 limit (0.15 headroom)."
        ),
        "applies_to": ["LOW_SUB_UNIVERSE_SHARPE", "overlay selection", "analyst fields"],
    },
    {
        "id": "decay_setting_cannot_smooth_a_fast_leg",
        "statement": (
            "Raising the backtest decay does not reduce turnover when the signal leg itself is fast-moving. "
            "Smooth the leg inside the expression instead."
        ),
        "evidence": (
            "Sentiment overlays kept 0.49-0.52 turnover at decay 20/30/45. Wrapping the leg in "
            "ts_mean(20) cut turnover to 0.177 and lifted fitness from 0.85 to 1.34."
        ),
        "applies_to": ["LOW_FITNESS", "HIGH_TURNOVER", "sentiment fields", "decay"],
    },
    {
        "id": "sentiment_weight_frontier_has_no_feasible_point",
        "statement": (
            "Sweeping the sentiment overlay weight traces a curve where fitness and sub-universe fail at "
            "opposite ends, with no weight satisfying both."
        ),
        "evidence": (
            "Weight 2.0 passed fitness (1.05) but missed sub-universe by 0.11; weight 3.0 passed "
            "sub-universe (0.59/0.59) but dropped fitness to 0.74. About 110 sentiment attempts, none submittable."
        ),
        "applies_to": ["LOW_FITNESS", "LOW_SUB_UNIVERSE_SHARPE", "sentiment fields"],
    },
    {
        "id": "sentiment_helps_sub_universe_not_hurts_it",
        "statement": (
            "Counter-intuitively, the sentiment leg improves sub-universe Sharpe and the implied-volatility "
            "core is what drags it down. Lowering the sentiment weight makes both metrics worse."
        ),
        "evidence": (
            "Weight 0.15 measured sub-universe 0.50 against a 0.94 limit; weight 3.0 measured 0.59 against "
            "a 0.59 limit. The limit falls because overall Sharpe falls, while the value rises."
        ),
        "applies_to": ["LOW_SUB_UNIVERSE_SHARPE", "weight selection", "sentiment fields"],
    },
    {
        "id": "more_components_can_raise_self_correlation",
        "statement": (
            "Adding a fourth leg does not necessarily decorrelate. A four-component structure that shares "
            "three legs with two submitted alphas correlates higher than the three-component version."
        ),
        "evidence": (
            "IV + ROE + EPS on volatility/size buckets passed at 0.6942. Adding a sentiment leg and moving "
            "to subindustry grouping measured 0.8269-0.8377, because the result now overlaps two pool members."
        ),
        "applies_to": ["SELF_CORRELATION", "component count", "grouping choice"],
    },
    {
        "id": "iv_skew_family_is_exhausted",
        "statement": (
            "Once several implied-volatility-skew alphas are submitted, the whole family is closed: every "
            "variant measured above 0.93 against the pool, including ones that previously passed at 0.38."
        ),
        "evidence": (
            "After submitting two IV-skew alphas, four formerly passing candidates re-measured 0.9455-0.9979. "
            "Roughly 200 attempts in this family."
        ),
        "applies_to": ["SELF_CORRELATION", "option fields", "family selection"],
    },
    {
        "id": "non_option_families_lack_standalone_strength",
        "statement": (
            "Pure analyst, sentiment and balance-sheet signals do not reach Sharpe 1.25 on their own, so they "
            "can only contribute as overlays on a stronger core."
        ),
        "evidence": "41 single-family candidates measured at most Sharpe 0.62.",
        "applies_to": ["LOW_SHARPE", "core selection"],
    },
    {
        "id": "price_reversal_shape_is_the_factor",
        "statement": (
            "group_neutralize(rank(-ts_rank(X, 250)), subindustry) is itself the factor, not the field X. "
            "Swapping X across returns, close/vwap, a volume-orthogonalised return residual and a "
            "customer-return sign yields the same alpha, so a new price field is not a new family."
        ),
        "evidence": (
            "Against the returns variant: residual 0.957, customer-return-sign 0.945, close/vwap 0.727. "
            "All four read different datasets yet collapse into one factor."
        ),
        "applies_to": ["SELF_CORRELATION", "price fields", "family selection"],
    },
    {
        "id": "price_reversal_grouping_and_window_do_not_decorrelate",
        "statement": (
            "For the price-reversal family, neither the neutralisation grouping nor the lookback window "
            "decorrelates. subindustry, industry and sector, at settings level or inside the expression, "
            "and windows of 250, 500 and 1000 all stay above 0.93."
        ),
        "evidence": "Six grouping variants measured 0.9327-0.9569; windows 500 and 1000 measured 0.9435 and 0.9385.",
        "applies_to": ["SELF_CORRELATION", "group_neutralize", "window sweeps"],
    },
    {
        "id": "smoothing_trades_sharpe_for_decorrelation_with_no_feasible_point",
        "statement": (
            "Smoothing the reversal signal with ts_mean does decorrelate, but Sharpe falls faster than "
            "correlation does, so no window satisfies both Sharpe >= 1.25 and correlation <= 0.70."
        ),
        "evidence": (
            "ts_mean over returns: m3 Sharpe 1.60 at 0.869, m5 1.33 at 0.768, m10 0.96 at 0.595, "
            "m20 0.97 at 0.468. At the 0.70 boundary Sharpe is about 1.1."
        ),
        "applies_to": ["SELF_CORRELATION", "LOW_SHARPE", "smoothing"],
    },
    {
        "id": "hump_threshold_is_inert_on_a_ranked_signal",
        "statement": (
            "hump does not work as a turnover lever on a ranked reversal signal. Thresholds from 0.01 to 0.5 "
            "produce identical results, all with turnover 0.0086 and Sharpe 0.12."
        ),
        "evidence": "Five thresholds on returns and three on the residual all returned turnover 0.0086-0.0087.",
        "applies_to": ["HIGH_TURNOVER", "LOW_TURNOVER", "hump"],
    },
    {
        "id": "volume_orthogonalised_residual_beats_plain_returns",
        "statement": (
            "Replacing returns with the residual of returns regressed on volume improves every metric at "
            "once: Sharpe, fitness, sub-universe headroom and self-correlation."
        ),
        "evidence": (
            "ts_regression(returns, volume, 250, rettype=0) measured Sharpe 2.13, fitness 1.15, "
            "sub-universe 1.92 against a 0.92 limit and self-correlation 0.3377, versus 1.95 / 1.05 / "
            "1.47 against 0.84 / 0.3714 for plain returns."
        ),
        "applies_to": ["ts_regression", "price fields", "core selection"],
    },
    {
        "id": "relationship_lead_lag_and_graph_centrality_are_dead",
        "statement": (
            "Competitor, partner and product-overlap returns carry no standalone signal, and neither do "
            "PageRank or HITS centrality on the competitor and customer graphs."
        ),
        "evidence": (
            "rel_ret_comp, rel_ret_part and rel_ret_all measured Sharpe 0.00, 0.10 and 0.39; "
            "graph centrality fields measured between -0.33 and 0.10. Only the customer-return sign "
            "reached Sharpe 1.82, and it is the same factor as price reversal."
        ),
        "applies_to": ["LOW_SHARPE", "relationship fields", "family selection"],
    },
    {
        "id": "only_fast_signals_clear_fitness",
        "statement": (
            "Fitness is gated by returns, not just Sharpe. The families that cleared it were fast "
            "(turnover 0.11-0.59, returns 0.05-0.17); every slow family capped out, because once "
            "turnover falls under the 0.125 floor, fitness depends only on Sharpe and returns."
        ),
        "evidence": (
            "Idiosyncratic risk capped at fitness 0.81 with returns 0.076; put-call ratio, beta, "
            "Parkinson volatility, IV term structure and sentiment buzz all stayed under Sharpe 0.70. "
            "The passing families were price reversal (returns 0.172) and news reaction (0.049 but Sharpe 1.40)."
        ),
        "applies_to": ["LOW_FITNESS", "family selection", "turnover"],
    },
    {
        "id": "nan_fill_can_raise_sharpe_on_event_driven_fields",
        "statement": (
            "On a news field that is null outside news days, the NaN fill does not merely fix "
            "CONCENTRATED_WEIGHT: it cuts turnover and raises Sharpe at the same time. On a slow "
            "risk field the same fill does the opposite."
        ),
        "evidence": (
            "news_max_up_ret went from Sharpe 0.97 at turnover 1.2068 to Sharpe 1.41 at 0.3906 with "
            "if_else(is_nan(x), 0, x). unsystematic_risk_last_360_days went from Sharpe 1.27 at "
            "turnover 0.1968 down to 0.91 at 0.1069, so the fill destroyed its signal."
        ),
        "applies_to": ["CONCENTRATED_WEIGHT", "HIGH_TURNOVER", "news fields", "nan fill"],
    },
    {
        "id": "news_reaction_family_is_independent_of_price_reversal",
        "statement": (
            "A news-driven intraday reaction signal is a genuinely separate family from price reversal: "
            "it correlates slightly negatively with the submitted reversal alpha, so it diversifies rather "
            "than duplicates. Its variants correlate 0.96-0.99 with each other, so it still yields one alpha."
        ),
        "evidence": (
            "group_neutralize(rank(-ts_rank(ts_mean(if_else(is_nan(news_max_up_ret), 0, news_max_up_ret), 20), 500)), "
            "subindustry) at decay 8 measured Sharpe 1.40, fitness 1.01, self-correlation 0.4179, and "
            "-0.128 against the submitted reversal alpha. Four passing variants correlated 0.9592-0.9942."
        ),
        "applies_to": ["SELF_CORRELATION", "news fields", "family selection"],
    },
    {
        "id": "widening_ts_rank_window_lifts_fitness",
        "statement": (
            "On a smoothed news signal, widening the ts_rank window is the cheapest fitness lever "
            "available: it beat both extra smoothing and higher decay."
        ),
        "evidence": (
            "At smoothing 20 and decay 16, window 250 measured fitness 0.79, window 500 measured 0.99 "
            "and window 750 measured 0.97. Raising decay to 30 at window 500 gave 0.95, worse than decay 8's 1.01."
        ),
        "applies_to": ["LOW_FITNESS", "window sweeps", "news fields"],
    },
    {
        "id": "group_rank_does_not_decorrelate_price_reversal",
        "statement": (
            "Replacing group_neutralize with group_rank changes the cross-sectional transform but not the "
            "factor. It passes the checks yet stays locked to the submitted reversal alpha."
        ),
        "evidence": (
            "group_rank(-ts_rank(returns, 250), subindustry) measured Sharpe 1.97 and fitness 0.99, but "
            "0.9525 against the submitted alpha and 0.9932 against the plain reversal variant."
        ),
        "applies_to": ["SELF_CORRELATION", "group_rank", "price fields"],
    },
]


def success_feedback(memory: dict[str, Any]) -> str:
    """Render success memory as prompt text for the next generation round."""
    lines = ["Success memory (structural induction over the whole registry):"]
    top = memory.get("top_features_by_pass_rate") or []
    if top:
        lines.append("- structural features with the highest pass rate:")
        for item in top[:8]:
            sharpe = item.get("mean_sharpe")
            corr = item.get("mean_self_corr")
            lines.append(
                f"  {item['feature']}: pass {item['pass_rate']:.2f} over n={item['n']}"
                + (f", mean Sharpe {sharpe:.2f}" if sharpe is not None else "")
                + (f", mean self-corr {corr:.2f}" if corr is not None else "")
            )
    promising = [item for item in (memory.get("promising_signatures") or []) if not item["saturated"]]
    if promising:
        lines.append("- structural signatures that pass checks and are NOT yet saturated:")
        for item in promising[:6]:
            lines.append(
                f"  {item['signature']} (pass {item['pass_rate']:.2f}, "
                f"mean Sharpe {item['mean_sharpe']:.2f})"
                if item.get("mean_sharpe") is not None
                else f"  {item['signature']} (pass {item['pass_rate']:.2f})"
            )
    saturated = memory.get("saturated_signatures") or []
    if saturated:
        lines.append("- signatures already exhausted, do not generate more of these:")
        for signature in saturated[:8]:
            lines.append(f"  {signature}")
    families = memory.get("field_family_stats") or {}
    exhausted_families = [
        family for family, stats in families.items() if stats.get("saturated")
    ]
    if exhausted_families:
        lines.append(
            "- signal-field families already in the pool. Reshaping these fields with a new "
            "transform does NOT create room, because correlation is driven by the fields:"
        )
        for family in exhausted_families[:8]:
            stats = families[family]
            lines.append(
                f"  {family} ({stats['n_passing']} passing over {stats['n']} tried, "
                f"{stats['n_active']} submitted)"
            )
    lines.append("- distilled rules from completed sweeps:")
    for rule in memory.get("distilled_rules") or []:
        lines.append(f"  [{rule['id']}] {rule['statement']}")
    lines.append(
        "Use this to pick a structure that has worked AND still has room. A signature that passes "
        "checks but is saturated is worth less than an untested signature with a plausible mechanism."
    )
    return "\n".join(lines)


def save_success_memory(memory: dict[str, Any], path: Path = SUCCESS_MEMORY_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(memory, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)
    return path


def load_success_memory(path: Path = SUCCESS_MEMORY_PATH) -> dict[str, Any]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}
