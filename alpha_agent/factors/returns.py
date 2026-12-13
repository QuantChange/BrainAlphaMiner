from __future__ import annotations

import numpy as np
import pandas as pd


def clean_returns(
    returns: pd.DataFrame,
    hard_cap: float = 0.5,
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
) -> pd.DataFrame:
    cleaned = returns.where(returns.abs() <= hard_cap)
    lower = cleaned.quantile(lower_quantile, axis=1)
    upper = cleaned.quantile(upper_quantile, axis=1)
    return pd.DataFrame(
        np.clip(cleaned.to_numpy(), lower.to_numpy()[:, None], upper.to_numpy()[:, None]),
        index=cleaned.index,
        columns=cleaned.columns,
    )
