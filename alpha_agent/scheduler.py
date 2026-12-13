from __future__ import annotations

import json
import os
import threading
import time
import traceback
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
from typing import Any, Callable

from alpha_agent.adoption import run_adoption_review
from alpha_agent.agents.deepseek import BudgetExceeded, DeepSeekClient
from alpha_agent.agents.evolution import FactorEvolutionSearch
from alpha_agent.agents.literature import LiteratureReviewAgent
from alpha_agent.config import PATHS
from alpha_agent.data.loader import load_research_data

DEFAULT_BUDGET_LIMIT_RMB = 18.0
DEFAULT_MIN_IC_TSTAT = 2.5758293035489004
DEFAULT_MAX_ALPHA191_CORR = 0.70
MODES = {"continuous", "market_hours", "daily_quota"}

FALLBACK_SEEDS: list[dict[str, str]] = [
    {
        "family": "seed_volatility_scaled_reversal",
        "expression": "rank(-1 * (close / mean(close, 5) - 1) / (std(returns, 20) + 0.0001))",
        "hypothesis": "Short-term reversal is stronger when recent returns are large relative to volatility.",
        "rationale": "Seed used when no curated factor summary is available.",
    },
    {
        "family": "seed_range_position",
        "expression": "rank(-1 * (close - min(low, 10)) / (max(high, 10) - min(low, 10) + 0.0001))",
        "hypothesis": "Names near the bottom of their recent range tend to revert.",
        "rationale": "Seed used when no curated factor summary is available.",
    },
]


def total_spent_rmb(log_path: Path) -> float:
    if not log_path.exists():
        return 0.0
    total = 0.0
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            total += float(json.loads(line).get("cost_rmb", 0.0))
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return total


def _load_seeds(agent_runs: Path, seed_count: int) -> list[dict[str, str]]:
    summary_path = agent_runs / "best_factor_summary.json"
    seeds: list[dict[str, str]] = []
    if summary_path.exists():
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            for item in payload.get("top_factors", [])[:seed_count]:
                expression = str(item.get("expression", "")).strip()
                if not expression:
                    continue
                seeds.append(
                    {
                        "family": str(item.get("family", "seed")),
                        "expression": expression,
                        "hypothesis": str(item.get("hypothesis", "Seed factor from the curated pool.")),
                        "rationale": str(item.get("rationale", "Seed factor from the curated pool.")),
                    }
                )
        except (json.JSONDecodeError, OSError):
            seeds = []
    if not seeds:
        seeds = [dict(item) for item in FALLBACK_SEEDS[:seed_count]]
    return seeds


def _load_registry(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _write_registry(path: Path, registry: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(registry, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    temporary.replace(path)


def run_mining_cycle(
    cycle_dir: Path,
    iterations: int = 2,
    candidates_per_expansion: int = 3,
    max_adoption_candidates: int = 3,
    max_variants: int = 4,
    min_literature_score: float = 0.6,
    min_ic_tstat: float = DEFAULT_MIN_IC_TSTAT,
    max_alpha191_corr: float = DEFAULT_MAX_ALPHA191_CORR,
    seed_count: int = 3,
    client: Any | None = None,
    data: Any | None = None,
) -> dict[str, Any]:
    cycle_dir = Path(cycle_dir)
    cycle_dir.mkdir(parents=True, exist_ok=True)
    agent_runs = PATHS.artifacts / "agent_runs"
    usage_log = agent_runs / "deepseek_usage.jsonl"
    budget_limit = float(os.getenv("DEEPSEEK_BUDGET_RMB", str(DEFAULT_BUDGET_LIMIT_RMB)))

    if client is None:
        spent = total_spent_rmb(usage_log)
        if spent >= budget_limit:
            raise BudgetExceeded(f"DeepSeek budget exhausted: {spent:.4f} / {budget_limit:.2f} RMB")
        client = DeepSeekClient(
            log_path=usage_log,
            budget_rmb=budget_limit,
            hard_stop_rmb=budget_limit,
            initial_spent_rmb=spent,
        )
    if data is None:
        data = load_research_data(PATHS.processed, require_macro=True)

    seeds = _load_seeds(agent_runs, seed_count)
    search = FactorEvolutionSearch(
        client,
        data,
        cycle_dir / "evolution",
        screen_alpha191=True,
        min_ic_tstat=min_ic_tstat,
        max_alpha191_corr=max_alpha191_corr,
        alpha191_cache_dir=agent_runs / "alpha191_cache",
    )
    search_summary = search.run(seeds, iterations=iterations, candidates_per_expansion=candidates_per_expansion)

    accepted_nodes = [node for node in search.nodes.values() if node.status == "accepted"]
    accepted_nodes.sort(key=lambda node: float(node.metrics.get("score", 0.0)), reverse=True)
    selected = accepted_nodes[:max_adoption_candidates]
    candidates = [
        {
            "family": node.family,
            "expression": node.expression,
            "hypothesis": node.hypothesis,
            "rationale": node.rationale,
        }
        for node in selected
    ]

    adoption_summary: dict[str, Any] = {
        "n_candidates": 0,
        "n_adopted": 0,
        "n_rejected_quant": 0,
        "n_rejected_literature": 0,
        "n_rejected_robustness": 0,
    }
    adopted_records: list[dict[str, Any]] = []
    if candidates:
        literature_agent = LiteratureReviewAgent(
            client,
            output_dir=cycle_dir / "literature",
            cache_dir=agent_runs / "literature_cache",
        )
        review, adoption_summary = run_adoption_review(
            data,
            candidates,
            literature_agent,
            cycle_dir / "adoption",
            min_literature_score=min_literature_score,
            max_variants=max_variants,
            screen_quant=True,
            alpha191_library=search.alpha191_library,
            min_ic_tstat=min_ic_tstat,
            max_alpha191_corr=max_alpha191_corr,
        )
        adopted = review[review["adoption_status"] == "adopted"]
        adopted_records = adopted.to_dict("records")

    registry_path = agent_runs / "adopted_registry.json"
    registry = _load_registry(registry_path)
    existing_expressions = {str(item.get("expression", "")) for item in registry}
    timestamp = datetime.now().isoformat(timespec="seconds")
    new_adopted = 0
    for record in adopted_records:
        expression = str(record.get("expression", ""))
        if not expression or expression in existing_expressions:
            continue
        registry.append(
            {
                "timestamp": timestamp,
                "cycle_dir": str(cycle_dir),
                "family": record.get("family", ""),
                "expression": expression,
                "hypothesis": record.get("hypothesis", ""),
                "literature_score": record.get("literature_score", 0.0),
                "valid_ic": record.get("valid_ic", 0.0),
                "valid_rank_ic": record.get("valid_rank_ic", 0.0),
                "valid_icir": record.get("valid_icir", 0.0),
                "valid_ic_tstat": record.get("valid_ic_tstat", 0.0),
                "valid_quintile_monotonic": record.get("valid_quintile_monotonic", False),
                "alpha191_max_corr": record.get("alpha191_max_corr", 1.0),
                "alpha191_top_name": record.get("alpha191_top_name", ""),
                "base_oos_ic": record.get("base_oos_ic", 0.0),
                "base_oos_top50_sharpe": record.get("base_oos_top50_sharpe", 0.0),
            }
        )
        existing_expressions.add(expression)
        new_adopted += 1
    _write_registry(registry_path, registry)

    summary = {
        "cycle_dir": str(cycle_dir),
        "timestamp": timestamp,
        "seeds": seeds,
        "evolution": search_summary,
        "n_accepted_quant": len(accepted_nodes),
        "n_adoption_candidates": len(candidates),
        "n_adopted": new_adopted,
        "n_adopted_review": int(adoption_summary.get("n_adopted", 0)),
        "adoption": adoption_summary,
        "adopted_factors": adopted_records,
        "spent_rmb": total_spent_rmb(usage_log),
        "budget_limit_rmb": budget_limit,
    }
    (cycle_dir / "cycle_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return summary


class MiningScheduler:
    def __init__(
        self,
        artifacts_dir: Path = PATHS.artifacts,
        cycle_runner: Callable[..., dict[str, Any]] | None = None,
        now_fn: Callable[[], datetime] | None = None,
        cooldown_seconds: float = 60.0,
        market_start: str = "09:00",
        market_end: str = "15:00",
        market_weekdays_only: bool = False,
        budget_limit_rmb: float | None = None,
        cycle_kwargs: dict[str, Any] | None = None,
        resume: bool = False,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.state_dir = self.artifacts_dir / "scheduler"
        self.state_path = self.state_dir / "state.json"
        self.usage_log = self.artifacts_dir / "agent_runs" / "deepseek_usage.jsonl"
        self.human_log_path = self.state_dir / "scheduler.log"
        self.event_log_path = self.state_dir / "scheduler_events.jsonl"
        self.cycle_runner = cycle_runner or run_mining_cycle
        self.now_fn = now_fn or (lambda: datetime.now().astimezone())
        self.cooldown_seconds = max(1.0, float(cooldown_seconds))
        self.market_start = dtime.fromisoformat(market_start)
        self.market_end = dtime.fromisoformat(market_end)
        self.market_weekdays_only = market_weekdays_only
        self.budget_limit_rmb = float(
            budget_limit_rmb
            if budget_limit_rmb is not None
            else os.getenv("DEEPSEEK_BUDGET_RMB", str(DEFAULT_BUDGET_LIMIT_RMB))
        )
        self.cycle_kwargs = cycle_kwargs or {}
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._state = self._load_state()
        if not resume:
            self._state["running"] = False
            self._state["mode"] = None
        self._refresh_day()
        self._refresh_budget()
        self._state["thread_alive"] = bool(self._thread and self._thread.is_alive())
        self._write_state()

    def _default_state(self) -> dict[str, Any]:
        return {
            "running": False,
            "mode": None,
            "quota": 0,
            "started_at": None,
            "updated_at": None,
            "today": date.today().isoformat(),
            "adopted_today": 0,
            "cycles_today": 0,
            "last_cycle_started_at": None,
            "last_cycle_finished_at": None,
            "last_cycle_status": None,
            "last_cycle_dir": None,
            "last_error": "",
            "current_stage": "idle",
            "budget_spent_rmb": 0.0,
            "budget_limit_rmb": self.budget_limit_rmb,
            "log_tail": [],
        }

    def _load_state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return self._default_state()
        try:
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return self._default_state()
        state = self._default_state()
        state.update(payload if isinstance(payload, dict) else {})
        return state

    def _write_state(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._state["updated_at"] = self.now_fn().isoformat(timespec="seconds")
        temporary = self.state_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self._state, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        temporary.replace(self.state_path)

    def _refresh_day(self) -> None:
        today = self.now_fn().date().isoformat()
        if self._state.get("today") != today:
            self._state["today"] = today
            self._state["adopted_today"] = 0
            self._state["cycles_today"] = 0

    def _refresh_budget(self) -> None:
        self._state["budget_spent_rmb"] = round(total_spent_rmb(self.usage_log), 6)
        self._state["budget_limit_rmb"] = self.budget_limit_rmb

    def _log(self, message: str, **details: Any) -> None:
        now = self.now_fn()
        line = f"[{now.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        tail = list(self._state.get("log_tail", []))
        tail.append(line)
        self._state["log_tail"] = tail[-40:]
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with self.human_log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        event = {"timestamp": now.isoformat(timespec="seconds"), "event": message, **details}
        with self.event_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")

    def status(self) -> dict[str, Any]:
        with self._lock:
            self._refresh_day()
            self._refresh_budget()
            self._state["thread_alive"] = bool(self._thread and self._thread.is_alive())
            return json.loads(json.dumps(self._state, ensure_ascii=False, default=str))

    def _in_market_hours(self, now: datetime) -> bool:
        if self.market_weekdays_only and now.weekday() >= 5:
            return False
        current = now.time().replace(tzinfo=None)
        return self.market_start <= current <= self.market_end

    def _seconds_until_market_open(self, now: datetime) -> float:
        candidate = now.replace(
            hour=self.market_start.hour,
            minute=self.market_start.minute,
            second=0,
            microsecond=0,
        )
        if self.market_weekdays_only:
            while candidate.weekday() >= 5:
                candidate += timedelta(days=1)
        if candidate <= now:
            candidate += timedelta(days=1)
            if self.market_weekdays_only:
                while candidate.weekday() >= 5:
                    candidate += timedelta(days=1)
        return max(30.0, (candidate - now).total_seconds())

    def _seconds_until_next_day(self, now: datetime) -> float:
        tomorrow = (now + timedelta(days=1)).replace(hour=0, minute=0, second=5, microsecond=0)
        return max(60.0, (tomorrow - now).total_seconds())

    def _missing_api_key(self) -> bool:
        return self.cycle_runner is run_mining_cycle and not os.getenv("DEEPSEEK_API_KEY")

    def start(self, mode: str, quota: int = 0) -> dict[str, Any]:
        if mode not in MODES:
            raise ValueError(f"Unsupported scheduler mode: {mode}")
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self.status()
            if self._missing_api_key():
                self._state["running"] = False
                self._state["mode"] = None
                self._state["last_error"] = "DEEPSEEK_API_KEY 未设置，无法启动自动挖掘"
                self._state["current_stage"] = "missing_api_key"
                self._write_state()
                self._log("start_rejected_missing_api_key")
                return self.status()
            self._refresh_day()
            self._refresh_budget()
            if self._state["budget_spent_rmb"] >= self.budget_limit_rmb:
                self._state["last_error"] = "DeepSeek 预算已用尽"
                self._write_state()
                return self.status()
            self._stop_event.clear()
            self._state.update(
                {
                    "running": True,
                    "mode": mode,
                    "quota": max(0, int(quota)) if mode == "daily_quota" else 0,
                    "started_at": self.now_fn().isoformat(timespec="seconds"),
                    "current_stage": "starting",
                    "last_error": "",
                }
            )
            self._write_state()
            self._log("scheduler_start", mode=mode, quota=self._state["quota"])
            self._thread = threading.Thread(target=self._loop, name="alpha-mining-scheduler", daemon=True)
            self._thread.start()
            return self.status()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._stop_event.set()
            self._state["running"] = False
            self._state["mode"] = None
            self._state["current_stage"] = "stopping"
            self._write_state()
            self._log("scheduler_stop_requested")
        return self.status()

    def run_once(self) -> dict[str, Any]:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return {"started": False, "reason": "a cycle is already running", **self.status()}
            if self._missing_api_key():
                self._state["last_error"] = "DEEPSEEK_API_KEY 未设置，无法启动自动挖掘"
                self._state["current_stage"] = "missing_api_key"
                self._write_state()
                return {"started": False, "reason": self._state["last_error"], **self.status()}
            self._stop_event.clear()
            self._state["running"] = True
            self._state["mode"] = "one_off"
            self._state["current_stage"] = "starting_one_off_cycle"
            self._write_state()
            self._log("one_off_cycle_start")
            self._thread = threading.Thread(target=self._one_off_loop, name="alpha-mining-one-off", daemon=True)
            self._thread.start()
            return {"started": True, **self.status()}

    def _one_off_loop(self) -> None:
        try:
            self._execute_cycle()
        finally:
            with self._lock:
                self._state["running"] = False
                self._state["mode"] = None
                self._state["current_stage"] = "idle"
                self._state["thread_alive"] = False
                self._write_state()

    def _loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                with self._lock:
                    self._refresh_day()
                    self._refresh_budget()
                    mode = self._state.get("mode")
                    if self._state["budget_spent_rmb"] >= self.budget_limit_rmb:
                        self._state["last_error"] = "DeepSeek 预算已用尽，调度器停止"
                        self._state["running"] = False
                        self._state["mode"] = None
                        self._state["current_stage"] = "budget_exhausted"
                        self._write_state()
                        self._log("budget_exhausted", spent=self._state["budget_spent_rmb"])
                        break
                    if mode == "market_hours" and not self._in_market_hours(self.now_fn()):
                        self._state["current_stage"] = "waiting_market_hours"
                        self._write_state()
                        wait_seconds = self._seconds_until_market_open(self.now_fn())
                    elif mode == "daily_quota" and self._state.get("quota", 0) > 0 and self._state.get("adopted_today", 0) >= self._state["quota"]:
                        self._state["current_stage"] = "daily_quota_met"
                        self._write_state()
                        wait_seconds = self._seconds_until_next_day(self.now_fn())
                    else:
                        wait_seconds = 0.0

                if wait_seconds > 0:
                    if self._stop_event.wait(min(wait_seconds, 60.0)):
                        break
                    continue
                self._execute_cycle()
                if self._stop_event.wait(self.cooldown_seconds):
                    break
        finally:
            with self._lock:
                self._state["running"] = False
                self._state["mode"] = None
                self._state["current_stage"] = "idle"
                self._state["thread_alive"] = False
                self._refresh_day()
                self._refresh_budget()
                self._write_state()
                self._log("scheduler_stopped")

    def _execute_cycle(self) -> None:
        if self._stop_event.is_set():
            return
        cycle_dir = self.artifacts_dir / "agent_runs" / ("scheduler_cycle_" + self.now_fn().strftime("%Y%m%d_%H%M%S"))
        with self._lock:
            self._state["current_stage"] = "running_cycle"
            self._state["last_cycle_started_at"] = self.now_fn().isoformat(timespec="seconds")
            self._state["last_cycle_dir"] = str(cycle_dir)
            self._state["last_error"] = ""
            self._write_state()
            self._log("cycle_start", cycle_dir=str(cycle_dir))
        try:
            result = self.cycle_runner(cycle_dir=cycle_dir, **self.cycle_kwargs)
            adopted = int(result.get("n_adopted", 0)) if isinstance(result, dict) else 0
            with self._lock:
                self._refresh_day()
                self._refresh_budget()
                self._state["cycles_today"] = int(self._state.get("cycles_today", 0)) + 1
                self._state["adopted_today"] = int(self._state.get("adopted_today", 0)) + adopted
                self._state["last_cycle_finished_at"] = self.now_fn().isoformat(timespec="seconds")
                self._state["last_cycle_status"] = "success"
                self._state["current_stage"] = "idle"
                self._write_state()
                self._log("cycle_finished", adopted=adopted, cycles_today=self._state["cycles_today"])
        except BudgetExceeded as exc:
            with self._lock:
                self._state["last_cycle_finished_at"] = self.now_fn().isoformat(timespec="seconds")
                self._state["last_cycle_status"] = "budget_exceeded"
                self._state["last_error"] = str(exc)
                self._state["current_stage"] = "budget_exhausted"
                self._state["running"] = False
                self._state["mode"] = None
                self._refresh_budget()
                self._write_state()
                self._log("budget_exceeded", error=str(exc))
            self._stop_event.set()
        except Exception as exc:  # noqa: BLE001 - scheduler keeps running after a failed cycle
            with self._lock:
                self._state["last_cycle_finished_at"] = self.now_fn().isoformat(timespec="seconds")
                self._state["last_cycle_status"] = "error"
                self._state["last_error"] = f"{type(exc).__name__}: {exc}"
                self._state["current_stage"] = "cycle_error"
                self._refresh_budget()
                self._write_state()
                self._log("cycle_error", error=self._state["last_error"], traceback=traceback.format_exc(limit=6))
