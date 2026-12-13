from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def price_coverage_report(
    intervals: pd.DataFrame,
    price_panel: pd.DataFrame,
    output_dir: Path,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    calendar = np.array(sorted(price_panel["date"].dropna().unique()), dtype="datetime64[ns]")
    if calendar.size == 0:
        raise ValueError("Price panel has no trading dates")

    price_dates = {
        ticker: np.array(sorted(group["date"].dropna().unique()), dtype="datetime64[ns]")
        for ticker, group in price_panel.groupby("ticker")
    }

    rows: list[dict[str, object]] = []
    for row in intervals.itertuples(index=False):
        start = np.datetime64(pd.Timestamp(row.valid_from), "ns")
        end = np.datetime64(pd.Timestamp(row.valid_to), "ns") if pd.notna(row.valid_to) else calendar[-1] + np.timedelta64(1, "D")
        expected = calendar[(calendar >= start) & (calendar < end)]
        observed = price_dates.get(row.ticker, np.array([], dtype="datetime64[ns]"))
        observed = observed[(observed >= start) & (observed < end)]
        coverage = float(len(observed) / len(expected)) if len(expected) else 0.0
        rows.append(
            {
                "ticker": row.ticker,
                "valid_from": pd.Timestamp(row.valid_from),
                "valid_to": pd.Timestamp(row.valid_to) if pd.notna(row.valid_to) else pd.NaT,
                "expected_days": len(expected),
                "observed_days": len(observed),
                "coverage": coverage,
                "is_current": pd.isna(row.valid_to),
                "status": "ok" if coverage >= 0.98 else "partial" if coverage > 0 else "missing",
            }
        )

    coverage = pd.DataFrame(rows)
    coverage.to_csv(output_dir / "price_interval_coverage.csv", index=False)
    delisting_gaps = coverage[(~coverage["is_current"]) & (coverage["status"] != "ok")]
    delisting_gaps.to_csv(output_dir / "delisting_gaps.csv", index=False)

    current = coverage[coverage["is_current"]]
    removed = coverage[~coverage["is_current"]]
    summary = {
        "n_intervals": int(len(coverage)),
        "n_tickers": int(coverage["ticker"].nunique()),
        "weighted_coverage": float(
            coverage["observed_days"].sum() / coverage["expected_days"].sum()
            if coverage["expected_days"].sum()
            else 0.0
        ),
        "current_weighted_coverage": float(
            current["observed_days"].sum() / current["expected_days"].sum()
            if current["expected_days"].sum()
            else 0.0
        ),
        "removed_weighted_coverage": float(
            removed["observed_days"].sum() / removed["expected_days"].sum()
            if removed["expected_days"].sum()
            else 0.0
        ),
        "missing_intervals": int((coverage["status"] == "missing").sum()),
        "partial_intervals": int((coverage["status"] == "partial").sum()),
        "delisting_gap_intervals": int(len(delisting_gaps)),
        "adjclose_fallback_rows": int(price_panel["adjclose_fallback"].sum()) if "adjclose_fallback" in price_panel else 0,
        "market_start": pd.Timestamp(calendar[0]).date().isoformat(),
        "market_end": pd.Timestamp(calendar[-1]).date().isoformat(),
    }
    (output_dir / "price_coverage.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def sec_coverage_report(facts: pd.DataFrame, output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if facts.empty:
        raise ValueError("SEC fundamentals table is empty")
    summary = {
        "n_tickers": int(facts["ticker"].nunique()),
        "n_rows": int(len(facts)),
        "n_concepts": int(facts["concept"].nunique()),
        "available_start": pd.Timestamp(facts["available_at"].min()).date().isoformat(),
        "available_end": pd.Timestamp(facts["available_at"].max()).date().isoformat(),
        "missing_value_ratio": float(facts["value"].isna().mean()),
        "top_concepts": facts["concept"].value_counts().head(20).to_dict(),
        "forms": facts["form"].value_counts().to_dict(),
    }
    (output_dir / "sec_coverage.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def macro_coverage_report(panel: pd.DataFrame, output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if panel.empty:
        raise ValueError("Macro panel is empty")
    missing = panel.isna().mean().sort_values(ascending=False)
    missing.to_csv(output_dir / "macro_missing_ratio.csv", header=["missing_ratio"])
    summary = {
        "start_date": pd.Timestamp(panel.index.min()).date().isoformat(),
        "end_date": pd.Timestamp(panel.index.max()).date().isoformat(),
        "n_rows": int(len(panel)),
        "n_series": int(panel.shape[1]),
        "overall_missing_ratio": float(panel.isna().mean().mean()),
        "missing_ratio_by_series": missing.to_dict(),
    }
    (output_dir / "macro_coverage.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def write_data_manifest(processed_dir: Path, output_path: Path) -> dict[str, object]:
    expected = [
        "universe_snapshots.parquet",
        "universe_intervals.parquet",
        "security_master.parquet",
        "price_panel.parquet",
        "pit_fundamentals.parquet",
        "macro_panel.parquet",
    ]
    files: dict[str, object] = {}
    for name in expected:
        path = processed_dir / name
        if not path.exists():
            files[name] = {"exists": False}
            continue
        frame = pd.read_parquet(path)
        files[name] = {"exists": True, "rows": int(len(frame)), "columns": int(frame.shape[1])}
    output_path.write_text(json.dumps(files, indent=2, ensure_ascii=False), encoding="utf-8")
    return files
