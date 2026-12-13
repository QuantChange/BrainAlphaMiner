from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from alpha_agent.factors.dsl import evaluate_factor, parse_factor

# Independent DSL implementation of a representative, OHLCV-only subset of the
# public JoinQuant Alpha191 formula definitions. No third-party source code is
# copied. Formulas that need intraday VWAP/amount, benchmark indices, or
# conditional operators not exposed by the factor DSL are intentionally omitted.
# Where the free data set lacks true VWAP/amount, typical price (H+L+C)/3 and
# close*volume are used as documented proxies.
ALPHA191_FACTORS: list[dict[str, str]] = [
    {"name": "alpha191_006", "family": "price_action", "expression": "-1 * rank(sign(delta(open * 0.85 + high * 0.15, 4)))"},
    {"name": "alpha191_014", "family": "reversal", "expression": "close - delay(close, 5)"},
    {"name": "alpha191_018", "family": "reversal", "expression": "close / delay(close, 5)"},
    {"name": "alpha191_020", "family": "reversal", "expression": "(close - delay(close, 6)) / delay(close, 6) * 100"},
    {"name": "alpha191_024", "family": "reversal", "expression": "mean(close - delay(close, 5), 5)"},
    {"name": "alpha191_026", "family": "trend", "expression": "(mean(close, 7) - close) + corr(vwap, delay(close, 5), 230)"},
    {"name": "alpha191_031", "family": "reversal", "expression": "(close - mean(close, 12)) / mean(close, 12) * 100"},
    {"name": "alpha191_032", "family": "volume_price", "expression": "-1 * sum(rank(corr(rank(high), rank(volume), 3)), 3)"},
    {"name": "alpha191_034", "family": "reversal", "expression": "mean(close, 12) / close"},
    {"name": "alpha191_037", "family": "momentum", "expression": "-1 * rank(sum(open, 5) * sum(returns, 5) - delay(sum(open, 5) * sum(returns, 5), 10))"},
    {"name": "alpha191_041", "family": "vwap", "expression": "-1 * rank(max(delta(vwap, 3), 5))"},
    {"name": "alpha191_042", "family": "volume_price", "expression": "-1 * rank(std(high, 10)) * corr(high, volume, 10)"},
    {"name": "alpha191_043", "family": "volume_price", "expression": "sum(volume * sign(delta(close, 1)), 6)"},
    {"name": "alpha191_045", "family": "vwap", "expression": "rank(delta(close * 0.6 + open * 0.4, 1)) * rank(corr(vwap, mean(volume, 150), 15))"},
    {"name": "alpha191_046", "family": "reversal", "expression": "(mean(close, 3) + mean(close, 6) + mean(close, 12) + mean(close, 24)) / (4 * close)"},
    {"name": "alpha191_048", "family": "volume_price", "expression": "-1 * rank(sign(delta(close, 1)) + delay(sign(delta(close, 1)), 1) + delay(sign(delta(close, 1)), 2)) * sum(volume, 5) / sum(volume, 20)"},
    {"name": "alpha191_054", "family": "price_action", "expression": "rank(std(abs(close - open), 5) + (close - open) + corr(close, open, 10))"},
    {"name": "alpha191_060", "family": "volume_price", "expression": "sum(((close - low) - (high - close)) / (high - low) * volume, 20)"},
    {"name": "alpha191_062", "family": "volume_price", "expression": "-1 * corr(high, rank(volume), 5)"},
    {"name": "alpha191_065", "family": "reversal", "expression": "mean(close, 6) / close"},
    {"name": "alpha191_066", "family": "reversal", "expression": "(close - mean(close, 6)) / mean(close, 6) * 100"},
    {"name": "alpha191_070", "family": "liquidity", "expression": "std(close * volume, 6)"},
    {"name": "alpha191_071", "family": "reversal", "expression": "(close - mean(close, 24)) / mean(close, 24) * 100"},
    {"name": "alpha191_074", "family": "vwap", "expression": "rank(corr(sum(low * 0.35 + vwap * 0.65, 20), sum(mean(volume, 40), 20), 7)) + rank(corr(rank(vwap), rank(volume), 6))"},
    {"name": "alpha191_076", "family": "liquidity", "expression": "std(abs(returns) / volume, 20) / mean(abs(returns) / volume, 20)"},
    {"name": "alpha191_080", "family": "volume", "expression": "(volume - delay(volume, 5)) / delay(volume, 5) * 100"},
    {"name": "alpha191_083", "family": "volume_price", "expression": "-1 * rank(cov(rank(high), rank(volume), 5))"},
    {"name": "alpha191_084", "family": "volume_price", "expression": "sum(volume * sign(delta(close, 1)), 20)"},
    {"name": "alpha191_088", "family": "momentum", "expression": "(close - delay(close, 20)) / delay(close, 20)"},
    {"name": "alpha191_090", "family": "vwap", "expression": "-1 * rank(corr(rank(vwap), rank(volume), 5))"},
    {"name": "alpha191_094", "family": "volume_price", "expression": "sum(volume * sign(delta(close, 1)), 30)"},
    {"name": "alpha191_095", "family": "liquidity", "expression": "std(close * volume, 20)"},
    {"name": "alpha191_097", "family": "volume", "expression": "std(volume, 10)"},
    {"name": "alpha191_099", "family": "volume_price", "expression": "-1 * rank(cov(rank(close), rank(volume), 5))"},
    {"name": "alpha191_100", "family": "volume", "expression": "std(volume, 20)"},
    {"name": "alpha191_104", "family": "volume_price", "expression": "-1 * delta(corr(high, volume, 5), 5) * rank(std(close, 20))"},
    {"name": "alpha191_105", "family": "volume_price", "expression": "corr(rank(open), rank(volume), 10)"},
    {"name": "alpha191_106", "family": "momentum", "expression": "close - delay(close, 20)"},
    {"name": "alpha191_107", "family": "price_action", "expression": "-1 * rank(open - delay(high, 1)) * rank(open - delay(close, 1)) * rank(open - delay(low, 1))"},
    {"name": "alpha191_110", "family": "range", "expression": "sum((high - delay(close, 1) + abs(high - delay(close, 1))) / 2, 20) / sum((delay(close, 1) - low + abs(delay(close, 1) - low)) / 2, 20) * 100"},
    {"name": "alpha191_112", "family": "momentum", "expression": "100 * sum(delta(close, 1), 12) / sum(abs(delta(close, 1)), 12)"},
    {"name": "alpha191_113", "family": "reversal", "expression": "-1 * rank(sum(delay(close, 5), 20) / 20) * corr(close, volume, 2) * rank(corr(sum(close, 5), sum(close, 20), 2))"},
    {"name": "alpha191_118", "family": "range", "expression": "sum(high - open, 20) / sum(open - low, 20) * 100"},
    {"name": "alpha191_120", "family": "vwap", "expression": "rank(vwap - close) / rank(vwap + close)"},
    {"name": "alpha191_127", "family": "momentum", "expression": "abs(100 * (close - max(close, 12)) / max(close, 12))"},
    {"name": "alpha191_129", "family": "reversal", "expression": "sum((abs(delta(close, 1)) - delta(close, 1)) / 2, 12)"},
    {"name": "alpha191_132", "family": "liquidity", "expression": "mean(close * volume, 20)"},
    {"name": "alpha191_134", "family": "volume_price", "expression": "(close - delay(close, 12)) / delay(close, 12) * volume"},
    {"name": "alpha191_136", "family": "volume_price", "expression": "-1 * rank(delta(returns, 3)) * corr(open, volume, 10)"},
]

ALPHA191_BY_NAME = {item["name"]: item for item in ALPHA191_FACTORS}


@dataclass(frozen=True)
class Alpha191Library:
    start: pd.Timestamp
    end: pd.Timestamp
    ranked: dict[str, pd.DataFrame]
    names: tuple[str, ...]

    def rows(self) -> int:
        first = next(iter(self.ranked.values()), None)
        return 0 if first is None else int(first.shape[0])


def _manifest_hash(expressions: dict[str, str], start: str, end: str, data_fingerprint: str) -> str:
    payload = json.dumps(
        {"expressions": expressions, "start": start, "end": end, "data": data_fingerprint},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _data_fingerprint(panels: dict[str, pd.DataFrame]) -> str:
    close = panels.get("close")
    if close is None or close.empty:
        return ""
    hashed = pd.util.hash_pandas_object(close, index=True).values
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def _with_proxy_fields(panels: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    result = dict(panels)
    if "vwap" not in result and {"high", "low", "close"}.issubset(result):
        result["vwap"] = (result["high"] + result["low"] + result["close"]) / 3.0
    return result


def build_alpha191_library(
    panels: dict[str, pd.DataFrame],
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    cache_dir: Path | None = None,
    warmup_days: int = 550,
    expressions: dict[str, str] | None = None,
    use_cache: bool = True,
    verbose: bool = False,
) -> Alpha191Library:
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    expression_map = expressions or {item["name"]: item["expression"] for item in ALPHA191_FACTORS}
    data_hash = _data_fingerprint(panels)
    manifest_hash = _manifest_hash(
        expression_map,
        start_ts.date().isoformat(),
        end_ts.date().isoformat(),
        data_hash,
    )
    names = tuple(expression_map)
    cache_path = None
    if cache_dir is not None:
        cache_path = Path(cache_dir) / f"{start_ts.date()}_{end_ts.date()}"
        manifest_path = cache_path / "manifest.json"
        if use_cache and manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest_names = tuple(manifest.get("names", []))
            if (
                manifest.get("hash") == manifest_hash
                and manifest_names
                and all((cache_path / f"{name}.parquet").exists() for name in manifest_names)
            ):
                ranked = {
                    name: pd.read_parquet(cache_path / f"{name}.parquet").sort_index()
                    for name in manifest_names
                }
                return Alpha191Library(start=start_ts, end=end_ts, ranked=ranked, names=manifest_names)

    warmup_start = start_ts - pd.Timedelta(days=warmup_days)
    sliced = {field: value.loc[warmup_start:end_ts] for field, value in _with_proxy_fields(panels).items()}
    ranked: dict[str, pd.DataFrame] = {}
    available_names: list[str] = []
    failures: dict[str, str] = {}
    for index, (name, expression) in enumerate(expression_map.items(), start=1):
        required = set(parse_factor(expression).fields)
        missing = sorted(required - set(sliced))
        if missing:
            failures[name] = f"missing fields: {', '.join(missing)}"
            continue
        try:
            values = evaluate_factor(expression, sliced)
        except Exception as exc:  # noqa: BLE001 - unsupported benchmark formulas are skipped, not fatal
            failures[name] = str(exc)
            continue
        window = values.loc[start_ts:end_ts]
        if window.empty:
            failures[name] = "empty evaluation window"
            continue
        ranked[name] = window.rank(axis=1, pct=True)
        available_names.append(name)
        if verbose and (index % 10 == 0 or index == len(expression_map)):
            print(f"[alpha191] {index}/{len(expression_map)} {name}", flush=True)

    if len(ranked) < 5:
        detail = "; ".join(f"{name}: {reason}" for name, reason in list(failures.items())[:5])
        raise ValueError(
            "Alpha191 correlation library requires at least 5 computable benchmark factors; "
            f"only {len(ranked)} computed. {detail}"
        )
    names = tuple(available_names)

    if cache_path is not None:
        cache_path.mkdir(parents=True, exist_ok=True)
        for name, frame in ranked.items():
            frame.to_parquet(cache_path / f"{name}.parquet")
        manifest = {
            "hash": manifest_hash,
            "data_fingerprint": data_hash,
            "start": start_ts.date().isoformat(),
            "end": end_ts.date().isoformat(),
            "names": list(names),
            "rows": int(next(iter(ranked.values())).shape[0]) if ranked else 0,
        }
        (cache_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return Alpha191Library(start=start_ts, end=end_ts, ranked=ranked, names=names)


def alpha191_correlations(
    factor_values: pd.DataFrame,
    library: Alpha191Library,
    min_days: int = 20,
) -> dict[str, object]:
    window = factor_values.loc[library.start : library.end]
    factor_rank = window.rank(axis=1, pct=True)
    rows: list[dict[str, object]] = []
    for name in library.names:
        benchmark = library.ranked[name]
        left, right = factor_rank.align(benchmark, join="inner")
        daily = left.corrwith(right, axis=1).replace([np.inf, -np.inf], np.nan).dropna()
        if len(daily) < min_days:
            continue
        rows.append(
            {
                "name": name,
                "family": ALPHA191_BY_NAME.get(name, {}).get("family", ""),
                "mean_corr": float(daily.mean()),
                "mean_abs_corr": float(daily.abs().mean()),
                "n_days": int(len(daily)),
            }
        )
    if not rows:
        return {
            "max_abs_mean_corr": 0.0,
            "top_name": "",
            "top_family": "",
            "top_corr": 0.0,
            "mean_abs_corr": 0.0,
            "n_factors": 0,
            "n_days": 0,
            "correlations": [],
        }
    top = max(rows, key=lambda row: abs(float(row["mean_corr"])))
    return {
        "max_abs_mean_corr": abs(float(top["mean_corr"])),
        "top_name": str(top["name"]),
        "top_family": str(top["family"]),
        "top_corr": float(top["mean_corr"]),
        "mean_abs_corr": float(np.mean([float(row["mean_abs_corr"]) for row in rows])),
        "n_factors": len(rows),
        "n_days": int(top["n_days"]),
        "correlations": sorted(rows, key=lambda row: abs(float(row["mean_corr"])), reverse=True),
    }


def alpha191_manifest() -> list[dict[str, str]]:
    return [
        {
            "name": item["name"],
            "family": item["family"],
            "expression": item["expression"],
        }
        for item in ALPHA191_FACTORS
    ]
