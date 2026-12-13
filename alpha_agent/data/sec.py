from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pandas as pd
import requests

SEC_COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SEC_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
SEC_FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A", "20-F", "40-F"}
CORE_CONCEPTS = {
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
    "NetIncomeLoss",
    "ProfitLoss",
    "OperatingIncomeLoss",
    "GrossProfit",
    "Assets",
    "Liabilities",
    "StockholdersEquity",
    "CommonStockholdersEquity",
    "CashAndCashEquivalentsAtCarryingValue",
    "NetCashProvidedByUsedInOperatingActivities",
    "NetCashProvidedByUsedInInvestingActivities",
    "NetCashProvidedByUsedInFinancingActivities",
    "EarningsPerShareDiluted",
    "EarningsPerShareBasic",
    "WeightedAverageNumberOfDilutedSharesOutstanding",
    "WeightedAverageNumberOfSharesOutstandingBasic",
    "CommonStockSharesOutstanding",
    "ResearchAndDevelopmentExpense",
    "SellingGeneralAndAdministrativeExpense",
    "LongTermDebt",
    "LongTermDebtCurrent",
    "DebtCurrent",
    "LiabilitiesCurrent",
}


def _get_json(url: str, timeout: int = 60, retries: int = 4) -> dict:
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = requests.get(
                url,
                timeout=timeout,
                headers={"User-Agent": f"alpha-agent-research/0.1 {os.getenv('SEC_CONTACT_EMAIL', 'contact@example.com')}"},
            )
            if response.status_code == 429 or response.status_code >= 500:
                raise RuntimeError(f"SEC HTTP {response.status_code}")
            response.raise_for_status()
            return response.json()
        except Exception as exc:  # noqa: BLE001 - SEC throttling is retried and surfaced
            last_error = exc
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"SEC request failed: {url}") from last_error


def download_company_tickers(cache_dir: Path) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "company_tickers.json"
    if not path.exists():
        payload = _get_json(SEC_COMPANY_TICKERS_URL)
        path.write_text(json.dumps(payload), encoding="utf-8")
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for item in payload.values():
        rows.append(
            {
                "ticker": item["ticker"].upper(),
                "cik": int(item["cik_str"]),
                "company_name": item["title"],
            }
        )
    return pd.DataFrame(rows).drop_duplicates("ticker").sort_values("ticker").reset_index(drop=True)


def download_company_files(
    ticker: str,
    cik: int,
    cache_dir: Path,
    pause_seconds: float = 0.2,
) -> dict[str, object]:
    company_dir = cache_dir / f"{cik:010d}"
    company_dir.mkdir(parents=True, exist_ok=True)
    submissions_path = company_dir / "submissions.json"
    facts_path = company_dir / "companyfacts.json"
    downloaded = False

    if not submissions_path.exists():
        payload = _get_json(SEC_SUBMISSIONS_URL.format(cik=cik))
        submissions_path.write_text(json.dumps(payload), encoding="utf-8")
        downloaded = True
        if pause_seconds > 0:
            time.sleep(pause_seconds)

    if not facts_path.exists():
        payload = _get_json(SEC_COMPANYFACTS_URL.format(cik=cik))
        facts_path.write_text(json.dumps(payload), encoding="utf-8")
        downloaded = True
        if pause_seconds > 0:
            time.sleep(pause_seconds)

    return {
        "ticker": ticker,
        "cik": cik,
        "status": "downloaded" if downloaded else "cached",
        "submissions_path": str(submissions_path),
        "companyfacts_path": str(facts_path),
    }


def _to_sec_ticker(ticker: str) -> str:
    return ticker.replace(".", "-")


def download_sec_companies(
    tickers: list[str],
    cache_dir: Path,
    pause_seconds: float = 0.2,
) -> pd.DataFrame:
    mapping = download_company_tickers(cache_dir)
    cik_by_ticker = mapping.set_index("ticker")["cik"].to_dict()
    records: list[dict[str, object]] = []
    for ticker in tickers:
        sec_ticker = _to_sec_ticker(ticker)
        if sec_ticker not in cik_by_ticker:
            records.append({"ticker": ticker, "cik": None, "status": "no_cik"})
            continue
        cik = int(cik_by_ticker[sec_ticker])
        try:
            records.append(download_company_files(ticker, cik, cache_dir, pause_seconds))
        except Exception as exc:  # noqa: BLE001 - per-company failures must not stop the batch
            records.append({"ticker": ticker, "cik": cik, "status": "error", "error": str(exc)})
    return pd.DataFrame(records)


def companyfacts_to_pit_facts(
    ticker: str,
    cik: int,
    payload: dict,
    concepts: set[str] | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for taxonomy, concepts_payload in payload.get("facts", {}).items():
        for concept, concept_payload in concepts_payload.items():
            if concepts is not None and concept not in concepts:
                continue
            for unit, facts in concept_payload.get("units", {}).items():
                for fact in facts:
                    if fact.get("form") not in SEC_FORMS:
                        continue
                    filed = fact.get("filed")
                    if not filed:
                        continue
                    rows.append(
                        {
                            "ticker": ticker,
                            "cik": cik,
                            "taxonomy": taxonomy,
                            "concept": concept,
                            "unit": unit,
                            "period_start": fact.get("start"),
                            "period_end": fact.get("end"),
                            "value": fact.get("val"),
                            "form": fact.get("form"),
                            "filed": filed,
                            "available_at": filed,
                            "accession": fact.get("accn"),
                            "fiscal_year": fact.get("fy"),
                            "fiscal_period": fact.get("fp"),
                            "frame": fact.get("frame"),
                        }
                    )

    facts = pd.DataFrame(rows)
    if facts.empty:
        return facts
    for column in ("period_start", "period_end", "filed", "available_at"):
        facts[column] = pd.to_datetime(facts[column], errors="coerce")
    facts = facts.drop_duplicates(
        ["ticker", "concept", "unit", "period_start", "period_end", "accession"]
    ).sort_values(["ticker", "available_at", "period_end"])
    return facts.reset_index(drop=True)


def build_pit_fundamentals(
    cache_dir: Path,
    output_path: Path,
    core_only: bool = True,
) -> pd.DataFrame:
    mapping = download_company_tickers(cache_dir)
    cik_to_ticker = mapping.set_index("cik")["ticker"].to_dict()
    frames: list[pd.DataFrame] = []
    for facts_path in sorted(cache_dir.glob("*/companyfacts.json")):
        cik = int(facts_path.parent.name)
        ticker = cik_to_ticker.get(cik)
        if ticker is None:
            continue
        payload = json.loads(facts_path.read_text(encoding="utf-8"))
        frames.append(
            companyfacts_to_pit_facts(
                ticker,
                cik,
                payload,
                concepts=CORE_CONCEPTS if core_only else None,
            )
        )

    if not frames:
        raise FileNotFoundError("No SEC companyfacts files found")
    facts = pd.concat(frames, ignore_index=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    facts.to_parquet(output_path, index=False)
    return facts


def fundamentals_as_of(
    facts: pd.DataFrame,
    ticker: str,
    as_of_date: str,
    concepts: list[str] | None = None,
) -> pd.DataFrame:
    as_of = pd.Timestamp(as_of_date)
    selected = facts[(facts["ticker"] == ticker) & (facts["available_at"] <= as_of)]
    if concepts:
        selected = selected[selected["concept"].isin(concepts)]
    selected = selected.sort_values(["concept", "period_end", "available_at"])
    return selected.drop_duplicates(["concept", "unit", "period_end"], keep="last").reset_index(drop=True)
