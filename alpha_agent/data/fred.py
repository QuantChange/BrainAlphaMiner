from __future__ import annotations

import io
import os
import time
from pathlib import Path

import pandas as pd
import requests

FRED_OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
DEFAULT_SERIES = [
    "DGS2",
    "DGS10",
    "T10Y2Y",
    "BAMLH0A0HYM2",
    "BAMLC0A0CM",
    "VIXCLS",
    "M2SL",
    "CPIAUCSL",
    "UNRATE",
    "PAYEMS",
    "INDPRO",
    "UMCSENT",
]


def _parse_fred_csv(content: str, series_id: str) -> pd.DataFrame:
    frame = pd.read_csv(io.StringIO(content))
    if "date" not in frame.columns or "value" not in frame.columns:
        raise ValueError("Unexpected FRED CSV schema")
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.dropna(subset=["date"])
    frame.insert(0, "series_id", series_id)
    frame["vintage"] = "current"
    return frame[["series_id", "date", "value", "vintage"]]


def _parse_fred_api(payload: dict, series_id: str, vintage: str) -> pd.DataFrame:
    observations = payload.get("observations", [])
    frame = pd.DataFrame(observations)
    if frame.empty:
        return pd.DataFrame(columns=["series_id", "date", "value", "vintage"])
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.dropna(subset=["date"])
    frame.insert(0, "series_id", series_id)
    frame["vintage"] = vintage
    return frame[["series_id", "date", "value", "vintage"]]


def download_fred_series(
    series_ids: list[str],
    start_date: str,
    end_date: str,
    cache_dir: Path,
    api_key: str | None = None,
    pause_seconds: float = 0.2,
) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for series_id in series_ids:
        path = cache_dir / f"{series_id}.parquet"
        if path.exists():
            records.append({"series_id": series_id, "status": "cached", "rows": len(pd.read_parquet(path))})
            continue

        try:
            if api_key:
                response = requests.get(
                    FRED_OBSERVATIONS_URL,
                    params={
                        "series_id": series_id,
                        "api_key": api_key,
                        "file_type": "json",
                        "observation_start": start_date,
                        "observation_end": end_date,
                    },
                    timeout=60,
                )
                response.raise_for_status()
                frame = _parse_fred_api(response.json(), series_id, "current")
            else:
                response = requests.get(
                    FRED_CSV_URL.format(series_id=series_id),
                    params={"cosd": start_date, "coed": end_date},
                    timeout=60,
                    headers={"User-Agent": "alpha-agent-research/0.1"},
                )
                response.raise_for_status()
                frame = _parse_fred_csv(response.text, series_id)

            frame.to_parquet(path, index=False)
            records.append({"series_id": series_id, "status": "downloaded", "rows": len(frame)})
        except Exception as exc:  # noqa: BLE001 - one failed series must not stop the batch
            records.append({"series_id": series_id, "status": "error", "rows": 0, "error": str(exc)})
        if pause_seconds > 0:
            time.sleep(pause_seconds)
    return pd.DataFrame(records)


def download_fred_vintage(
    series_id: str,
    as_of_date: str,
    cache_dir: Path,
    api_key: str,
) -> pd.DataFrame:
    if not api_key:
        raise ValueError("FRED_API_KEY is required for vintage data")
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{series_id}_asof_{as_of_date}.parquet"
    if path.exists():
        return pd.read_parquet(path)

    response = requests.get(
        FRED_OBSERVATIONS_URL,
        params={
            "series_id": series_id,
            "api_key": api_key,
            "file_type": "json",
            "realtime_start": as_of_date,
            "realtime_end": as_of_date,
        },
        timeout=60,
    )
    response.raise_for_status()
    frame = _parse_fred_api(response.json(), series_id, as_of_date)
    frame.to_parquet(path, index=False)
    return frame


def build_macro_panel(cache_dir: Path, output_path: Path) -> pd.DataFrame:
    paths = sorted(cache_dir.glob("*.parquet"))
    paths = [path for path in paths if "_asof_" not in path.stem]
    if not paths:
        raise FileNotFoundError(f"No FRED series files found in {cache_dir}")
    long_panel = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    long_panel["date"] = pd.to_datetime(long_panel["date"])
    long_panel = long_panel.sort_values(["date", "series_id"]).reset_index(drop=True)
    long_panel.to_parquet(output_path.with_name("macro_series.parquet"), index=False)
    wide = long_panel.pivot(index="date", columns="series_id", values="value").sort_index()
    wide.to_parquet(output_path, index=True)
    return wide


def fred_api_key_from_env() -> str | None:
    return os.getenv("FRED_API_KEY")
