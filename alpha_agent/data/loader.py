from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class ResearchData:
    universe_intervals: pd.DataFrame
    security_master: pd.DataFrame
    price_panel: pd.DataFrame
    pit_fundamentals: pd.DataFrame | None = None
    macro_panel: pd.DataFrame | None = None


def _require_columns(frame: pd.DataFrame, columns: set[str], name: str) -> None:
    missing = columns.difference(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {sorted(missing)}")


def load_research_data(
    processed_dir: Path,
    require_fundamentals: bool = False,
    require_macro: bool = False,
) -> ResearchData:
    intervals = pd.read_parquet(processed_dir / "universe_intervals.parquet")
    master = pd.read_parquet(processed_dir / "security_master.parquet")
    prices = pd.read_parquet(processed_dir / "price_panel.parquet")
    _require_columns(intervals, {"ticker", "valid_from", "valid_to"}, "universe_intervals")
    _require_columns(master, {"ticker", "first_seen", "last_seen"}, "security_master")
    _require_columns(prices, {"date", "ticker", "adjclose"}, "price_panel")

    fundamentals_path = processed_dir / "pit_fundamentals.parquet"
    macro_path = processed_dir / "macro_panel.parquet"
    fundamentals = pd.read_parquet(fundamentals_path) if fundamentals_path.exists() else None
    macro = pd.read_parquet(macro_path) if macro_path.exists() else None

    if require_fundamentals and fundamentals is None:
        raise FileNotFoundError(fundamentals_path)
    if require_macro and macro is None:
        raise FileNotFoundError(macro_path)
    if fundamentals is not None:
        _require_columns(fundamentals, {"ticker", "concept", "available_at", "value"}, "pit_fundamentals")

    return ResearchData(
        universe_intervals=intervals,
        security_master=master,
        price_panel=prices,
        pit_fundamentals=fundamentals,
        macro_panel=macro,
    )
