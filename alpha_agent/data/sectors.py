from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

SECTOR_RULES = [
    ("Health Care", ["pharmaceutical", "surgical", "medical", "hospital", "biological", "diagnostic", "health"]),
    ("Information Technology", ["computer", "semiconductor", "software", "electronic", "data processing", "communications equipment"]),
    ("Financials", ["bank", "insurance", "finance", "security brokers", "investment", "savings"]),
    ("Real Estate", ["reit", "real estate"]),
    ("Utilities", ["electric", "gas transmission", "water", "utility"]),
    ("Energy", ["oil", "gas", "petroleum", "coal", "energy"]),
    ("Materials", ["chemical", "steel", "mining", "paper", "packaging", "metals", "aluminum", "copper"]),
    ("Consumer Staples", ["food", "beverage", "tobacco", "household", "grocery"]),
    ("Consumer Discretionary", ["retail", "apparel", "auto", "hotel", "restaurant", "entertainment", "home furnishings", "footwear"]),
    ("Communication Services", ["broadcast", "telecommunication", "publishing", "cable", "advertising"]),
    ("Industrials", ["machinery", "aerospace", "defense", "construction", "trucking", "railroad", "air transportation", "industrial"]),
]


def sic_description_to_sector(description: str | None) -> str:
    if not description:
        return "Unknown"
    text = description.lower()
    for sector, keywords in SECTOR_RULES:
        if any(keyword in text for keyword in keywords):
            return sector
    return "Unknown"


def build_sector_history(sec_cache_dir: Path, output_path: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for path in sorted(sec_cache_dir.glob("*/submissions.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        sector = sic_description_to_sector(payload.get("sicDescription"))
        filing_dates = payload.get("filings", {}).get("recent", {}).get("filingDate", [])
        as_of = max(filing_dates) if filing_dates else ""
        for ticker in payload.get("tickers", []):
            rows.append(
                {
                    "ticker": str(ticker).upper(),
                    "sector": sector,
                    "valid_from": pd.Timestamp("1900-01-01"),
                    "valid_to": pd.NaT,
                    "source": "SEC submissions current SIC",
                    "pit_status": "static_sic_proxy",
                    "as_of": as_of,
                }
            )
    history = pd.DataFrame(rows).drop_duplicates(["ticker", "valid_from"]).sort_values(["ticker", "valid_from"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    history.to_parquet(output_path, index=False)
    return history


def sector_map_as_of(history: pd.DataFrame, date: str) -> pd.DataFrame:
    as_of = pd.Timestamp(date)
    active = history[
        (history["valid_from"] <= as_of)
        & (history["valid_to"].isna() | (as_of < history["valid_to"]))
    ]
    return active[["ticker", "sector"]].drop_duplicates("ticker").reset_index(drop=True)


def build_sector_map(sec_cache_dir: Path, output_path: Path) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    for path in sorted(sec_cache_dir.glob("*/submissions.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        sector = sic_description_to_sector(payload.get("sicDescription"))
        for ticker in payload.get("tickers", []):
            rows.append(
                {
                    "ticker": str(ticker).upper(),
                    "sic": str(payload.get("sic", "")),
                    "sic_description": payload.get("sicDescription", ""),
                    "sector": sector,
                }
            )
    sectors = pd.DataFrame(rows).drop_duplicates("ticker").sort_values("ticker").reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sectors.to_parquet(output_path, index=False)
    return sectors

