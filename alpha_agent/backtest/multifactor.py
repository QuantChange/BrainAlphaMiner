from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_agent.backtest.portfolio import _prepare_returns, _run_portfolio, _timing_exposure
from alpha_agent.data.loader import ResearchData
from alpha_agent.factors.dsl import evaluate_factor
from alpha_agent.factors.exposure import build_style_exposures, neutralize_cross_section


def _cap_weights(row: pd.Series, max_weight: float) -> pd.Series:
    weights = row.fillna(0.0).clip(lower=0.0)
    total = float(weights.sum())
    weights = pd.Series(1.0 / len(weights), index=weights.index) if total <= 0 else weights / total
    for _ in range(20):
        weights = weights.clip(upper=max_weight)
        shortfall = 1.0 - float(weights.sum())
        if shortfall <= 1e-12:
            break
        capacity = (max_weight - weights).clip(lower=0.0)
        if capacity.sum() <= 1e-12:
            break
        weights += shortfall * capacity / capacity.sum()
    return weights


def build_composite_factor(
    panels: dict[str, pd.DataFrame],
    factors: list[dict[str, str]],
    forward_returns: pd.DataFrame,
    neutralize: bool = False,
    exposures: dict[str, pd.DataFrame] | None = None,
    sector_map: pd.DataFrame | None = None,
    ic_window: int = 60,
    max_weight: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = [factor["name"] for factor in factors]
    ranks: dict[str, pd.Series] = {}
    ics: dict[str, pd.Series] = {}
    for factor in factors:
        values = evaluate_factor(factor["expression"], panels)
        if neutralize and exposures:
            values = neutralize_cross_section(values, exposures, sector_map)
        ranks[factor["name"]] = values.rank(axis=1, pct=True).fillna(0.5)
        ics[factor["name"]] = values.corrwith(forward_returns, axis=1)

    ic_frame = pd.concat(ics, axis=1)
    rolling_mean = ic_frame.rolling(ic_window, min_periods=20).mean()
    rolling_std = ic_frame.rolling(ic_window, min_periods=20).std().replace(0, np.nan)
    raw_weights = (rolling_mean / rolling_std).shift(1).clip(lower=0.0, upper=max_weight)
    weight_sum = raw_weights.sum(axis=1)
    normalized = raw_weights.div(weight_sum.replace(0, np.nan), axis=0)
    fallback = pd.DataFrame(1.0 / len(names), index=normalized.index, columns=names)
    valid_rows = normalized.notna().all(axis=1) & (normalized.sum(axis=1) > 0)
    weights = normalized.where(valid_rows, fallback)
    weights = weights.apply(lambda row: _cap_weights(row, max_weight), axis=1)

    composite = None
    for name in names:
        component = ranks[name].mul(weights[name], axis=0)
        composite = component if composite is None else composite.add(component, fill_value=0.0)
    return composite, weights


def multifactor_portfolio_backtest(
    data: ResearchData,
    state: pd.DataFrame,
    factors: list[dict[str, str]],
    timing_expressions: list[str],
    start_date: str,
    end_date: str,
    top_k: int = 50,
    cost_bps: float = 10.0,
    rebalance_frequency: str = "M",
    buffer_multiplier: float = 3.0,
    min_exposure: float = 0.5,
    holding_bonus: float = 0.05,
    neutralize: bool = False,
    sector_map: pd.DataFrame | None = None,
    ic_window: int = 60,
    max_weight: float = 0.5,
) -> tuple[pd.DataFrame, dict[str, float], pd.DataFrame]:
    adjclose, returns, tradable = _prepare_returns(data)
    panels = {
        field: data.price_panel.pivot(index="date", columns="ticker", values=field).sort_index()
        for field in ("open", "high", "low", "close", "adjclose", "volume")
        if field in data.price_panel.columns
    }
    panels["returns"] = returns
    forward_returns = returns.shift(-1)
    exposures = build_style_exposures(data) if neutralize else None
    composite, weights = build_composite_factor(
        panels,
        factors,
        forward_returns,
        neutralize=neutralize,
        exposures=exposures,
        sector_map=sector_map,
        ic_window=ic_window,
        max_weight=max_weight,
    )
    exposure = _timing_exposure(state, timing_expressions, adjclose.index, 5, min_exposure)
    result, metrics = _run_portfolio(
        adjclose,
        returns,
        tradable,
        composite,
        exposure,
        start_date,
        end_date,
        top_k,
        cost_bps,
        rebalance_frequency,
        buffer_multiplier,
        holding_bonus,
    )
    return result, metrics, weights
