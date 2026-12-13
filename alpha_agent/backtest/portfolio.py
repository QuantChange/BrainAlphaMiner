from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_agent.data.market_state import _membership_matrix
from alpha_agent.data.loader import ResearchData
from alpha_agent.evaluation.metrics import performance_metrics
from alpha_agent.factors.dsl import evaluate_factor
from alpha_agent.factors.exposure import build_style_exposures, neutralize_cross_section
from alpha_agent.factors.returns import clean_returns
from alpha_agent.factors.timing_dsl import TIMING_FIELDS, evaluate_timing_expression


def _rebalance_dates(dates: pd.DatetimeIndex, frequency: str) -> set[pd.Timestamp]:
    if frequency == "D":
        return set(dates)
    if frequency == "W":
        periods = dates.to_period("W-FRI")
    elif frequency == "M":
        periods = dates.to_period("M")
    else:
        raise ValueError("frequency must be D, W, or M")
    return set(dates.to_series().groupby(periods).max().tolist())


def _prepare_returns(data: ResearchData) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    adjclose = data.price_panel.pivot(index="date", columns="ticker", values="adjclose").sort_index()
    returns = adjclose.pct_change(fill_method=None)
    membership = _membership_matrix(data.universe_intervals, adjclose.index, adjclose.columns)
    tradable = membership & adjclose.notna() & (adjclose > 0)
    returns = returns.where(tradable)
    returns = clean_returns(returns)
    return adjclose, returns, tradable


def _timing_exposure(
    state: pd.DataFrame,
    timing_expressions: list[str],
    dates: pd.DatetimeIndex,
    smoothing: int,
    min_exposure: float = 0.0,
) -> pd.Series:
    if not timing_expressions:
        return pd.Series(1.0, index=dates)
    fields = {field: state[field] for field in TIMING_FIELDS if field in state.columns}
    standardized = []
    for expression in timing_expressions:
        raw = evaluate_timing_expression(expression, fields).reindex(dates)
        rolling_std = raw.rolling(20, min_periods=10).std().replace(0, np.nan)
        standardized.append((raw - raw.rolling(20, min_periods=10).mean()) / rolling_std)
    combo = sum(standardized) / len(standardized)
    raw_exposure = 0.5 + 0.5 * np.tanh(combo)
    raw_exposure = min_exposure + (1.0 - min_exposure) * raw_exposure
    exposure = raw_exposure.rolling(smoothing, min_periods=1).mean().shift(1).fillna(min_exposure)
    return exposure.clip(0.0, 1.0)


def _run_portfolio(
    adjclose: pd.DataFrame,
    returns: pd.DataFrame,
    tradable: pd.DataFrame,
    factor_values: pd.DataFrame | None,
    exposure: pd.Series,
    start_date: str,
    end_date: str,
    top_k: int,
    cost_bps: float,
    rebalance_frequency: str,
    buffer_multiplier: float = 2.0,
    holding_bonus: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, float]]:
    dates = adjclose.index[(adjclose.index >= pd.Timestamp(start_date)) & (adjclose.index <= pd.Timestamp(end_date))]
    if len(dates) < 2:
        raise ValueError("At least two trading dates are required")
    rebalance_dates = _rebalance_dates(dates, rebalance_frequency)
    factor_rank = factor_values.rank(axis=1, pct=True) if factor_values is not None else None
    weights = pd.Series(0.0, index=adjclose.columns)
    current_holdings: list[str] = []
    nav = 1.0
    records: list[dict[str, object]] = []

    for index, date in enumerate(dates):
        daily_returns = returns.loc[date].fillna(0.0)
        gross_return = float((weights * daily_returns).sum())
        nav *= 1.0 + gross_return
        drifted = weights * (1.0 + daily_returns)
        weights = drifted / (1.0 + gross_return) if (1.0 + gross_return) > 0 else weights * 0.0

        turnover = 0.0
        cost = 0.0
        n_holdings = int((weights > 0).sum())
        if date in rebalance_dates and index < len(dates) - 1:
            eligible = tradable.loc[date]
            if factor_rank is None:
                selected = eligible[eligible].index.tolist()
            else:
                ranked = factor_rank.loc[date].where(eligible).dropna().sort_values(ascending=False)
                if holding_bonus and current_holdings:
                    held = pd.Series(0.0, index=ranked.index)
                    held.loc[held.index.isin(current_holdings)] = holding_bonus
                    ranked = (ranked + held).sort_values(ascending=False)
                buffer_size = max(top_k, int(round(top_k * buffer_multiplier)))
                buffer_names = ranked.head(buffer_size).index.tolist()
                kept = [ticker for ticker in current_holdings if ticker in buffer_names]
                replacements = [ticker for ticker in ranked.index if ticker not in kept][: max(0, top_k - len(kept))]
                selected = kept + replacements
                selected = selected[:top_k]
                current_holdings = selected
            base = pd.Series(0.0, index=adjclose.columns)
            if selected:
                base.loc[selected] = 1.0 / len(selected)
            target = base * float(exposure.loc[date])
            turnover = float((target - weights).abs().sum())
            cost = turnover * cost_bps / 10_000.0
            nav *= 1.0 - cost
            weights = target
            n_holdings = len(selected) if exposure.loc[date] > 0 else 0

        records.append(
            {
                "date": date,
                "nav": nav,
                "gross_return": gross_return,
                "cost": cost,
                "turnover": turnover,
                "exposure": float(exposure.loc[date]),
                "n_holdings": n_holdings,
            }
        )

    result = pd.DataFrame(records).set_index("date")
    metrics = performance_metrics(result["nav"])
    metrics.update(
        {
            "average_exposure": float(result["exposure"].mean()),
            "average_turnover": float(result["turnover"].mean()),
            "total_cost": float(result["cost"].sum()),
        }
    )
    return result, metrics


def unified_portfolio_backtest(
    data: ResearchData,
    state: pd.DataFrame,
    factor_expression: str,
    timing_expressions: list[str],
    start_date: str,
    end_date: str,
    top_k: int = 50,
    cost_bps: float = 10.0,
    rebalance_frequency: str = "W",
    timing_smoothing: int = 5,
    buffer_multiplier: float = 2.0,
    min_exposure: float = 0.0,
    neutralize: bool = False,
    sector_map: pd.DataFrame | None = None,
    holding_bonus: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, float]]:
    adjclose, returns, tradable = _prepare_returns(data)
    panels = {
        field: data.price_panel.pivot(index="date", columns="ticker", values=field).sort_index()
        for field in ("open", "high", "low", "close", "adjclose", "volume")
        if field in data.price_panel.columns
    }
    panels["returns"] = adjclose.pct_change(fill_method=None)
    factor_values = evaluate_factor(factor_expression, panels)
    if neutralize:
        factor_values = neutralize_cross_section(factor_values, build_style_exposures(data), sector_map)
    exposure = _timing_exposure(state, timing_expressions, adjclose.index, timing_smoothing, min_exposure)
    return _run_portfolio(
        adjclose,
        returns,
        tradable,
        factor_values,
        exposure,
        start_date,
        end_date,
        top_k,
        cost_bps,
        rebalance_frequency,
        buffer_multiplier,
        holding_bonus,
    )


def always_long_factor_backtest(
    data: ResearchData,
    factor_expression: str,
    start_date: str,
    end_date: str,
    top_k: int = 50,
    cost_bps: float = 10.0,
    rebalance_frequency: str = "W",
    buffer_multiplier: float = 2.0,
    neutralize: bool = False,
    sector_map: pd.DataFrame | None = None,
    holding_bonus: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, float]]:
    adjclose, returns, tradable = _prepare_returns(data)
    panels = {
        field: data.price_panel.pivot(index="date", columns="ticker", values=field).sort_index()
        for field in ("open", "high", "low", "close", "adjclose", "volume")
        if field in data.price_panel.columns
    }
    panels["returns"] = adjclose.pct_change(fill_method=None)
    factor_values = evaluate_factor(factor_expression, panels)
    if neutralize:
        factor_values = neutralize_cross_section(factor_values, build_style_exposures(data), sector_map)
    exposure = pd.Series(1.0, index=adjclose.index)
    return _run_portfolio(
        adjclose,
        returns,
        tradable,
        factor_values,
        exposure,
        start_date,
        end_date,
        top_k,
        cost_bps,
        rebalance_frequency,
        buffer_multiplier,
        holding_bonus,
    )


def equal_weight_universe_backtest(
    data: ResearchData,
    start_date: str,
    end_date: str,
    cost_bps: float = 10.0,
    rebalance_frequency: str = "W",
) -> tuple[pd.DataFrame, dict[str, float]]:
    adjclose, returns, tradable = _prepare_returns(data)
    exposure = pd.Series(1.0, index=adjclose.index)
    return _run_portfolio(
        adjclose,
        returns,
        tradable,
        None,
        exposure,
        start_date,
        end_date,
        top_k=10_000,
        cost_bps=cost_bps,
        rebalance_frequency=rebalance_frequency,
    )
