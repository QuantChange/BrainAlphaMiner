from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from alpha_agent.config import YAHOO_CHART_URL


def _cache_path(cache_dir: Path, ticker: str) -> Path:
    safe_ticker = re.sub(r"[^A-Za-z0-9._-]+", "_", ticker)
    return cache_dir / f"{safe_ticker}.parquet"


def _to_yahoo_ticker(ticker: str) -> str:
    return ticker.replace(".", "-")


def _parse_chart_payload(payload: dict) -> pd.DataFrame:
    chart = payload.get("chart", {})
    result = chart.get("result")
    if not result:
        return pd.DataFrame()

    item = result[0]
    timestamps = item.get("timestamp", [])
    if not timestamps:
        return pd.DataFrame()

    quote = item.get("indicators", {}).get("quote", [{}])[0]
    adjusted = item.get("indicators", {}).get("adjclose", [{}])[0].get("adjclose", [None] * len(timestamps))
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": quote.get("open", [None] * len(timestamps)),
            "high": quote.get("high", [None] * len(timestamps)),
            "low": quote.get("low", [None] * len(timestamps)),
            "close": quote.get("close", [None] * len(timestamps)),
            "volume": quote.get("volume", [None] * len(timestamps)),
            "adjclose": adjusted,
        }
    )
    frame["date"] = pd.to_datetime(frame["timestamp"], unit="s", utc=True).dt.tz_convert(None).dt.normalize()
    frame = frame.drop(columns="timestamp")
    return frame.dropna(subset=["close"]).reset_index(drop=True)


def download_one_ticker(
    ticker: str,
    start_date: str,
    end_date: str,
    cache_dir: Path,
    timeout: int = 30,
    retries: int = 3,
) -> dict[str, object]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _cache_path(cache_dir, ticker)
    missing_path = path.with_suffix(".missing.json")
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)

    if missing_path.exists():
        metadata = json.loads(missing_path.read_text(encoding="utf-8"))
        checked_at = pd.Timestamp(metadata["checked_at"])
        if pd.Timestamp.now(tz="UTC") - checked_at < pd.Timedelta(days=30):
            return {"ticker": ticker, "status": "not_found_cached", "rows": 0, "path": None}

    if path.exists():
        cached = pd.read_parquet(path)
        if not cached.empty and cached["date"].min() <= start + pd.Timedelta(days=7) and cached["date"].max() >= end - pd.Timedelta(days=7):
            return {"ticker": ticker, "status": "cached", "rows": len(cached), "path": str(path)}

    period1 = int(start.tz_localize("UTC").timestamp())
    period2 = int((end + pd.Timedelta(days=1)).tz_localize("UTC").timestamp())
    url = YAHOO_CHART_URL.format(ticker=_to_yahoo_ticker(ticker))
    params = {
        "period1": period1,
        "period2": period2,
        "interval": "1d",
        "events": "div,splits",
        "includeAdjustedClose": "true",
    }

    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = requests.get(
                url,
                params=params,
                timeout=timeout,
                headers={"User-Agent": "alpha-agent-research/0.1"},
            )
            if response.status_code == 404:
                missing_path.write_text(
                    json.dumps({"ticker": ticker, "checked_at": datetime.now(timezone.utc).isoformat()}),
                    encoding="utf-8",
                )
                return {"ticker": ticker, "status": "not_found", "rows": 0, "path": None}
            if response.status_code == 429 or response.status_code >= 500:
                raise RuntimeError(f"HTTP {response.status_code} from Yahoo")
            response.raise_for_status()
            frame = _parse_chart_payload(response.json())
            if frame.empty:
                missing_path.write_text(
                    json.dumps({"ticker": ticker, "checked_at": datetime.now(timezone.utc).isoformat()}),
                    encoding="utf-8",
                )
                return {"ticker": ticker, "status": "not_found", "rows": 0, "path": None}

            frame.insert(0, "ticker", ticker)
            frame.to_parquet(path, index=False)
            missing_path.unlink(missing_ok=True)
            metadata = {
                "ticker": ticker,
                "source": "yahoo_chart",
                "downloaded_at": datetime.now(timezone.utc).isoformat(),
                "start_date": start.date().isoformat(),
                "end_date": end.date().isoformat(),
                "rows": len(frame),
            }
            path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            return {"ticker": ticker, "status": "downloaded", "rows": len(frame), "path": str(path)}
        except Exception as exc:  # noqa: BLE001 - network failures are retried and reported
            last_error = exc
            if attempt < retries - 1:
                time.sleep(2 ** attempt)

    return {"ticker": ticker, "status": "error", "rows": 0, "path": None, "error": str(last_error)}


def download_prices(
    tickers: list[str],
    start_date: str,
    end_date: str,
    cache_dir: Path,
    pause_seconds: float = 0.2,
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for ticker in tickers:
        records.append(download_one_ticker(ticker, start_date, end_date, cache_dir))
        if pause_seconds > 0:
            time.sleep(pause_seconds)
    return pd.DataFrame(records)


def build_price_panel(cache_dir: Path, output_path: Path) -> pd.DataFrame:
    paths = sorted(cache_dir.glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No cached price files found in {cache_dir}")
    panel = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"])
    invalid_adjusted = panel["adjclose"].isna() | (panel["adjclose"] <= 0)
    panel["adjclose_fallback"] = invalid_adjusted & (panel["close"] > 0)
    panel.loc[invalid_adjusted & (panel["close"] > 0), "adjclose"] = panel.loc[
        invalid_adjusted & (panel["close"] > 0), "close"
    ]
    panel = panel.sort_values(["date", "ticker"]).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(output_path, index=False)
    return panel
