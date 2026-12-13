from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import requests

from alpha_agent.config import SP500_HISTORY_URL


def download_sp500_history(destination: Path, url: str = SP500_HISTORY_URL) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(
        url,
        timeout=60,
        headers={"User-Agent": "alpha-agent-research/0.1"},
    )
    response.raise_for_status()
    destination.write_bytes(response.content)
    return destination


def load_sp500_history(path: Path) -> pd.DataFrame:
    history = pd.read_csv(path)
    required = {"date", "tickers"}
    missing = required.difference(history.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    history["date"] = pd.to_datetime(history["date"], errors="raise")
    history = history.sort_values("date").reset_index(drop=True)
    if history["date"].duplicated().any():
        raise ValueError("Historical constituent file contains duplicate dates")
    if history.empty:
        raise ValueError("Historical constituent file is empty")
    return history


def history_to_snapshots(history: pd.DataFrame) -> pd.DataFrame:
    records: list[tuple[pd.Timestamp, str]] = []
    for date, tickers in history[["date", "tickers"]].itertuples(index=False, name=None):
        if pd.isna(tickers):
            continue
        symbols = [symbol.strip() for symbol in str(tickers).split(",") if symbol.strip()]
        records.extend((date, symbol) for symbol in symbols)

    snapshots = pd.DataFrame(records, columns=["date", "ticker"])
    snapshots = snapshots.drop_duplicates().sort_values(["date", "ticker"]).reset_index(drop=True)
    if snapshots.empty:
        raise ValueError("No constituents found in historical file")
    return snapshots


def snapshots_to_intervals(history: pd.DataFrame, snapshots: pd.DataFrame) -> pd.DataFrame:
    dates = history["date"].tolist()
    members_by_date = {
        date: set(group["ticker"].tolist())
        for date, group in snapshots.groupby("date", sort=False)
    }

    records: list[dict[str, object]] = []
    open_positions: dict[str, pd.Timestamp] = {}
    previous_members: set[str] = set()

    for index, date in enumerate(dates):
        members = members_by_date.get(date, set())
        if index == 0:
            open_positions = {ticker: date for ticker in members}
            previous_members = members
            continue

        removed = previous_members - members
        added = members - previous_members

        for ticker in sorted(removed):
            valid_from = open_positions.pop(ticker)
            records.append(
                {
                    "ticker": ticker,
                    "valid_from": valid_from,
                    "valid_to": date,
                    "announced_date": pd.NaT,
                    "effective_date": valid_from,
                    "source": "fja05680/sp500",
                }
            )

        for ticker in sorted(added):
            open_positions[ticker] = date

        previous_members = members

    for ticker, valid_from in sorted(open_positions.items()):
        records.append(
            {
                "ticker": ticker,
                "valid_from": valid_from,
                "valid_to": pd.NaT,
                "announced_date": pd.NaT,
                "effective_date": valid_from,
                "source": "fja05680/sp500",
            }
        )

    intervals = pd.DataFrame(records)
    intervals["valid_from"] = pd.to_datetime(intervals["valid_from"])
    intervals["valid_to"] = pd.to_datetime(intervals["valid_to"])
    intervals["announced_date"] = pd.to_datetime(intervals["announced_date"])
    intervals["effective_date"] = pd.to_datetime(intervals["effective_date"])
    intervals = intervals.sort_values(["ticker", "valid_from"]).reset_index(drop=True)
    return intervals


def build_security_master(intervals: pd.DataFrame, last_snapshot_date: pd.Timestamp) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for ticker, group in intervals.groupby("ticker", sort=True):
        valid_to = group["valid_to"].dropna()
        currently_active = bool(group["valid_to"].isna().any())
        last_seen = last_snapshot_date if currently_active else valid_to.max() - pd.Timedelta(days=1)
        rows.append(
            {
                "ticker": ticker,
                "first_seen": group["valid_from"].min(),
                "last_seen": last_seen,
                "n_intervals": len(group),
                "currently_active": currently_active,
                "source": "fja05680/sp500",
            }
        )
    return pd.DataFrame(rows)


def universe_as_of(intervals: pd.DataFrame, date: str | pd.Timestamp) -> list[str]:
    as_of = pd.Timestamp(date)
    mask = (intervals["valid_from"] <= as_of) & (
        intervals["valid_to"].isna() | (as_of < intervals["valid_to"])
    )
    return sorted(intervals.loc[mask, "ticker"].unique().tolist())


def validate_universe(
    history: pd.DataFrame,
    snapshots: pd.DataFrame,
    intervals: pd.DataFrame,
) -> dict[str, object]:
    counts = snapshots.groupby("date").size()
    invalid_intervals = intervals["valid_to"].notna() & (intervals["valid_to"] <= intervals["valid_from"])
    duplicate_snapshots = snapshots.duplicated(["date", "ticker"]).sum()
    start_date = history["date"].min()
    early_min_count = int(counts.loc[counts.index < pd.Timestamp("2001-01-01")].min()) if (counts.index < pd.Timestamp("2001-01-01")).any() else None

    errors: list[str] = []
    if duplicate_snapshots:
        errors.append(f"Duplicate date-ticker rows: {duplicate_snapshots}")
    if invalid_intervals.any():
        errors.append(f"Invalid membership intervals: {int(invalid_intervals.sum())}")
    if counts.empty:
        errors.append("No membership snapshots")

    warnings: list[str] = []
    if early_min_count is not None and early_min_count < 490:
        warnings.append(
            f"Pre-2001 membership is incomplete (minimum {early_min_count} tickers); "
            "use 2002 or later for long backtests."
        )
    if start_date > pd.Timestamp("2002-01-01"):
        warnings.append("History starts after 2002; long-backtest coverage is reduced.")

    return {
        "start_date": start_date.date().isoformat(),
        "end_date": history["date"].max().date().isoformat(),
        "n_snapshots": int(history.shape[0]),
        "n_unique_tickers": int(snapshots["ticker"].nunique()),
        "min_members": int(counts.min()),
        "median_members": float(counts.median()),
        "max_members": int(counts.max()),
        "n_intervals": int(intervals.shape[0]),
        "pre_2001_min_members": early_min_count,
        "errors": errors,
        "warnings": warnings,
        "ok": not errors,
    }


def build_universe(history_path: Path, output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    history = load_sp500_history(history_path)
    snapshots = history_to_snapshots(history)
    intervals = snapshots_to_intervals(history, snapshots)
    master = build_security_master(intervals, history["date"].max())
    report = validate_universe(history, snapshots, intervals)

    snapshots.to_parquet(output_dir / "universe_snapshots.parquet", index=False)
    intervals.to_parquet(output_dir / "universe_intervals.parquet", index=False)
    master.to_parquet(output_dir / "security_master.parquet", index=False)
    (output_dir / "universe_quality.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if not report["ok"]:
        raise ValueError(f"Universe validation failed: {report['errors']}")
    return report
