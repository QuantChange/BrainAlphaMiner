from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from alpha_agent.data.loader import ResearchData
from alpha_agent.factors.dsl import evaluate_factor
from alpha_agent.factors.returns import clean_returns


def _membership_matrix(
    intervals: pd.DataFrame,
    dates: pd.DatetimeIndex,
    tickers: pd.Index,
) -> pd.DataFrame:
    matrix = pd.DataFrame(False, index=dates, columns=tickers)
    date_values = dates.values.astype("datetime64[ns]")
    ticker_to_column = {ticker: index for index, ticker in enumerate(tickers)}
    for row in intervals.itertuples(index=False):
        column = ticker_to_column.get(row.ticker)
        if column is None:
            continue
        start = int(np.searchsorted(date_values, np.datetime64(pd.Timestamp(row.valid_from), "ns"), side="left"))
        end = (
            int(np.searchsorted(date_values, np.datetime64(pd.Timestamp(row.valid_to), "ns"), side="left"))
            if pd.notna(row.valid_to)
            else len(dates)
        )
        if end > start:
            matrix.iloc[start:end, column] = True
    return matrix


def build_market_state(
    data: ResearchData,
    factor_expression: str,
    output_path: Path,
) -> tuple[pd.DataFrame, pd.Series]:
    price = data.price_panel
    panels = {
        field: price.pivot(index="date", columns="ticker", values=field).sort_index()
        for field in ("open", "high", "low", "close", "adjclose", "volume")
        if field in price.columns
    }
    adjclose = panels["adjclose"]
    returns = adjclose.pct_change(fill_method=None)
    panels["returns"] = returns
    membership = _membership_matrix(data.universe_intervals, adjclose.index, adjclose.columns)
    tradable = membership & adjclose.notna() & (adjclose > 0)
    returns = returns.where(tradable)
    returns = clean_returns(returns)

    market_return = returns.mean(axis=1)
    breadth = (returns > 0).where(tradable).mean(axis=1)
    dispersion = returns.where(tradable).std(axis=1)
    relative_volume = panels["volume"] / panels["volume"].rolling(20, min_periods=10).mean()
    market_relative_volume = relative_volume.where(tradable).mean(axis=1)

    factor_values = evaluate_factor(factor_expression, panels)
    factor_tradable = tradable & factor_values.notna()
    factor_rank = factor_values.rank(axis=1, pct=True)
    long_mask = factor_tradable & (factor_rank >= 0.8)
    short_mask = factor_tradable & (factor_rank <= 0.2)
    next_returns = returns.shift(-1)
    long_return = next_returns.where(long_mask).mean(axis=1)
    short_return = next_returns.where(short_mask).mean(axis=1)
    factor_ls_return = long_return - short_return
    factor_ic = factor_values.corrwith(next_returns, axis=1)

    valid_count = factor_tradable.sum(axis=1).clip(lower=1)
    top_threshold = 1.0 - 50.0 / valid_count
    top_mask = factor_tradable & factor_rank.ge(top_threshold, axis=0)
    market_next_return = next_returns.mean(axis=1)
    top50_return = next_returns.where(top_mask).mean(axis=1)
    top50_excess = top50_return - market_next_return

    state = pd.DataFrame(index=adjclose.index)
    state["market_return"] = market_return
    state["market_vol_20"] = market_return.rolling(20, min_periods=10).std()
    state["breadth_20"] = breadth.rolling(20, min_periods=10).mean()
    state["dispersion_20"] = dispersion.rolling(20, min_periods=10).mean()
    state["relative_volume_20"] = market_relative_volume.rolling(20, min_periods=10).mean()
    state["factor_ic_20"] = factor_ic.rolling(20, min_periods=10).mean()
    state["factor_ic_change_5"] = state["factor_ic_20"].diff(5)
    state["factor_ls_momentum_20"] = factor_ls_return.rolling(20, min_periods=10).sum()
    state["factor_ls_vol_20"] = factor_ls_return.rolling(20, min_periods=10).std()
    state["factor_instability_20"] = state["factor_ls_vol_20"] / state["market_vol_20"].replace(0, np.nan)
    state["factor_top50_excess_return"] = top50_excess
    state["factor_top50_momentum_20"] = top50_excess.rolling(20, min_periods=10).sum()
    state["factor_top50_vol_20"] = top50_excess.rolling(20, min_periods=10).std()
    state["factor_top50_hit_20"] = (top50_excess > 0).rolling(20, min_periods=10).mean()

    if data.macro_panel is not None:
        macro = data.macro_panel.copy()
        macro.index = pd.to_datetime(macro.index)
        daily_series = [series for series in ("DGS2", "DGS10", "T10Y2Y", "BAMLH0A0HYM2", "BAMLC0A0CM", "VIXCLS") if series in macro.columns]
        macro_daily = macro[daily_series].reindex(state.index).ffill()
        state["term_spread"] = macro_daily.get("T10Y2Y", macro_daily.get("DGS10", pd.Series(index=state.index)) - macro_daily.get("DGS2", pd.Series(index=state.index)))
        state["credit_spread"] = macro_daily.get("BAMLH0A0HYM2", pd.Series(index=state.index, dtype=float))
        state["ig_spread"] = macro_daily.get("BAMLC0A0CM", pd.Series(index=state.index, dtype=float))
        state["vix"] = macro_daily.get("VIXCLS", pd.Series(index=state.index, dtype=float))
        state["rate_change_20"] = macro_daily.get("DGS10", pd.Series(index=state.index, dtype=float)).diff(20)
        state["credit_change_20"] = state["credit_spread"].diff(20)

    state["factor_ls_return"] = factor_ls_return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    state.to_parquet(output_path)
    return state, factor_ls_return
