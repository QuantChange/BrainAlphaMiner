from __future__ import annotations

import numpy as np
import pandas as pd


def max_drawdown(nav: pd.Series) -> float:
    if nav.empty:
        return 0.0
    running_peak = nav.cummax()
    drawdown = nav / running_peak - 1.0
    return float(drawdown.min())


def performance_metrics(nav: pd.Series, periods_per_year: int = 252) -> dict[str, float]:
    if nav.empty or len(nav) < 2:
        return {
            "cumulative_return": 0.0,
            "annualized_return": 0.0,
            "annualized_volatility": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "calmar": 0.0,
        }

    returns = nav.pct_change().dropna()
    total_return = float(nav.iloc[-1] / nav.iloc[0] - 1.0)
    annualized_return = float((nav.iloc[-1] / nav.iloc[0]) ** (periods_per_year / len(returns)) - 1.0)
    annualized_volatility = float(returns.std(ddof=1) * np.sqrt(periods_per_year))
    sharpe = float(returns.mean() / returns.std(ddof=1) * np.sqrt(periods_per_year)) if returns.std(ddof=1) > 0 else 0.0
    mdd = max_drawdown(nav)
    calmar = float(annualized_return / abs(mdd)) if mdd < 0 else 0.0

    return {
        "cumulative_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "calmar": calmar,
    }
