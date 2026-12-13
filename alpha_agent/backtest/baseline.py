from __future__ import annotations

import pandas as pd

from alpha_agent.data.universe import universe_as_of
from alpha_agent.evaluation.metrics import performance_metrics


def equal_weight_baseline(
    price_panel: pd.DataFrame,
    intervals: pd.DataFrame,
    start_date: str,
    end_date: str,
    cost_bps: float = 10.0,
    delisting_assumption: float | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    prices = price_panel.pivot(index="date", columns="ticker", values="adjclose").sort_index()
    returns = prices.pct_change(fill_method=None)
    dates = prices.index[(prices.index >= pd.Timestamp(start_date)) & (prices.index <= pd.Timestamp(end_date))]
    if len(dates) < 2:
        raise ValueError("At least two trading dates are required for a backtest")

    monthly_last_dates = dates.to_series().groupby(dates.to_period("M")).max().tolist()
    rebalance_dates = set(monthly_last_dates)
    rebalance_dates.add(dates[0])

    weights = pd.Series(0.0, index=prices.columns)
    nav = 1.0
    records: list[dict[str, object]] = []

    for index, date in enumerate(dates):
        daily_returns = returns.loc[date].copy()
        exited_missing = pd.Series(False, index=prices.columns)
        if delisting_assumption is not None:
            members_today = set(universe_as_of(intervals, date))
            exited_missing = (weights > 0) & daily_returns.isna() & (~prices.columns.isin(members_today))
            daily_returns.loc[exited_missing] = delisting_assumption
        daily_returns = daily_returns.fillna(0.0)
        gross_return = float((weights * daily_returns).sum())
        delisting_return = float((weights * daily_returns * exited_missing).sum())
        nav *= 1.0 + gross_return

        drifted = weights * (1.0 + daily_returns)
        drifted.loc[exited_missing] = 0.0
        drifted_total = float(drifted.sum())
        weights = drifted / drifted_total if drifted_total > 0 else weights * 0.0

        turnover = 0.0
        cost = 0.0
        n_holdings = int((weights > 0).sum())

        if date in rebalance_dates and index < len(dates) - 1:
            members = universe_as_of(intervals, date)
            tradable = [
                ticker
                for ticker in members
                if ticker in prices.columns
                and pd.notna(prices.loc[date, ticker])
                and prices.loc[date, ticker] > 0
            ]
            target = pd.Series(0.0, index=prices.columns)
            if tradable:
                target.loc[tradable] = 1.0 / len(tradable)

            turnover = float((target - weights).abs().sum())
            cost = turnover * cost_bps / 10_000.0
            nav *= 1.0 - cost
            weights = target
            n_holdings = len(tradable)

        records.append(
            {
                "date": date,
                "nav": nav,
                "gross_return": gross_return,
                "cost": cost,
                "turnover": turnover,
                "n_holdings": n_holdings,
                "delisting_events": int(exited_missing.sum()),
                "delisting_return_applied": delisting_return,
            }
        )

    result = pd.DataFrame(records).set_index("date")
    metrics = performance_metrics(result["nav"])
    metrics["average_turnover"] = float(result["turnover"].mean())
    metrics["total_cost"] = float(result["cost"].sum())
    metrics["delisting_events"] = int(result["delisting_events"].sum())
    metrics["delisting_return_applied"] = float(result["delisting_return_applied"].sum())
    return result, metrics
