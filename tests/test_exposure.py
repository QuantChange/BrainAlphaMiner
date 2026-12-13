from __future__ import annotations

import pandas as pd

from alpha_agent.data.sectors import sector_map_as_of, sic_description_to_sector
from alpha_agent.factors.exposure import neutralize_cross_section


def test_sector_mapping() -> None:
    assert sic_description_to_sector("Pharmaceutical Preparations") == "Health Care"
    assert sic_description_to_sector("Semiconductors") == "Information Technology"
    assert sic_description_to_sector(None) == "Unknown"


def test_neutralize_cross_section_removes_linear_exposure() -> None:
    dates = pd.bdate_range("2020-01-01", periods=5)
    tickers = [f"S{i}" for i in range(60)]
    beta = pd.DataFrame([range(60)] * 5, index=dates, columns=tickers, dtype=float)
    factor = beta * 2.0 + 1.0
    residual = neutralize_cross_section(factor, {"beta": beta}, min_obs=30)
    assert residual.notna().sum().sum() > 0
    assert abs(residual.mean(axis=1).mean()) < 1e-8


def test_sector_map_as_of() -> None:
    history = pd.DataFrame(
        {
            "ticker": ["A", "A", "B"],
            "sector": ["Tech", "Health", "Financials"],
            "valid_from": pd.to_datetime(["1900-01-01", "2021-01-01", "1900-01-01"]),
            "valid_to": pd.to_datetime(["2021-01-01", None, None]),
        }
    )
    assert sector_map_as_of(history, "2020-06-30").set_index("ticker").loc["A", "sector"] == "Tech"
    assert sector_map_as_of(history, "2022-06-30").set_index("ticker").loc["A", "sector"] == "Health"
