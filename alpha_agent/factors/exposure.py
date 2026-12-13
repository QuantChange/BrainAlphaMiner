from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_agent.data.loader import ResearchData


def build_style_exposures(data: ResearchData) -> dict[str, pd.DataFrame]:
    adjclose = data.price_panel.pivot(index="date", columns="ticker", values="adjclose").sort_index()
    volume = data.price_panel.pivot(index="date", columns="ticker", values="volume").sort_index()
    close = data.price_panel.pivot(index="date", columns="ticker", values="close").sort_index()
    returns = adjclose.pct_change(fill_method=None)
    market_return = returns.mean(axis=1)
    market_variance = market_return.rolling(60, min_periods=30).var()
    beta = returns.rolling(60, min_periods=30).cov(market_return).div(market_variance, axis=0)
    volatility = returns.rolling(20, min_periods=10).std() * np.sqrt(252)
    momentum = adjclose.pct_change(20, fill_method=None)
    dollar_volume = (close * volume).rolling(20, min_periods=10).mean()
    liquidity = np.log(dollar_volume.where(dollar_volume > 0))
    return {
        "beta_60": beta,
        "volatility_20": volatility,
        "momentum_20": momentum,
        "liquidity_20": liquidity,
    }


def neutralize_cross_section(
    factor_values: pd.DataFrame,
    exposures: dict[str, pd.DataFrame],
    sector_map: pd.DataFrame | None = None,
    min_obs: int = 50,
) -> pd.DataFrame:
    aligned = {name: frame.reindex_like(factor_values) for name, frame in exposures.items()}
    sector_series = None
    if sector_map is not None and not sector_map.empty:
        sector_series = sector_map.set_index("ticker")["sector"].reindex(factor_values.columns).fillna("Unknown")

    output = pd.DataFrame(np.nan, index=factor_values.index, columns=factor_values.columns)
    for date in factor_values.index:
        row = factor_values.loc[date]
        valid = row.notna()
        if valid.sum() < min_obs:
            continue
        design_columns = [frame.loc[date] for frame in aligned.values()]
        design = pd.concat(design_columns, axis=1)
        if sector_series is not None:
            dummies = pd.get_dummies(sector_series, dtype=float)
            design = pd.concat([design, dummies], axis=1)
        design = design.loc[valid].replace([np.inf, -np.inf], np.nan)
        y = row.loc[valid].to_numpy(dtype=float)
        X = design.to_numpy(dtype=float)
        complete = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if complete.sum() < min_obs:
            continue
        X_complete = np.column_stack([np.ones(complete.sum()), X[complete]])
        beta, *_ = np.linalg.lstsq(X_complete, y[complete], rcond=None)
        residual = y[complete] - X_complete @ beta
        output.loc[date, design.index[complete]] = residual
    return output
