from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from alpha_agent.scheduler import MiningScheduler, run_mining_cycle, total_spent_rmb


class Clock:
    def __init__(self, current: datetime) -> None:
        self.current = current

    def __call__(self) -> datetime:
        return self.current


def wait_for(predicate, timeout: float = 5.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return bool(predicate())


def fake_cycle(cycle_dir: Path, **kwargs) -> dict[str, object]:
    cycle_dir = Path(cycle_dir)
    cycle_dir.mkdir(parents=True, exist_ok=True)
    (cycle_dir / "cycle_summary.json").write_text("{}", encoding="utf-8")
    return {"n_adopted": 1}


def test_total_spent_rmb(tmp_path) -> None:
    log_path = tmp_path / "usage.jsonl"
    log_path.write_text(
        json.dumps({"cost_rmb": 0.5}) + "\n" + json.dumps({"cost_rmb": 0.25}) + "\n",
        encoding="utf-8",
    )
    assert total_spent_rmb(log_path) == 0.75


def test_run_once_updates_state(tmp_path) -> None:
    clock = Clock(datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc))
    scheduler = MiningScheduler(
        artifacts_dir=tmp_path,
        cycle_runner=fake_cycle,
        now_fn=clock,
        cooldown_seconds=0.05,
        budget_limit_rmb=100.0,
    )
    try:
        result = scheduler.run_once()
        assert result["started"] is True
        assert wait_for(lambda: not scheduler.status()["thread_alive"])
        status = scheduler.status()
        assert status["cycles_today"] == 1
        assert status["adopted_today"] == 1
        assert status["last_cycle_status"] == "success"
    finally:
        scheduler.stop()


def test_daily_quota_mode_counts_then_waits(tmp_path) -> None:
    clock = Clock(datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc))
    scheduler = MiningScheduler(
        artifacts_dir=tmp_path,
        cycle_runner=fake_cycle,
        now_fn=clock,
        cooldown_seconds=0.05,
        budget_limit_rmb=100.0,
    )
    try:
        scheduler.start("daily_quota", quota=1)
        assert wait_for(lambda: scheduler.status()["cycles_today"] >= 1)
        status = scheduler.status()
        assert status["adopted_today"] == 1
        assert status["mode"] == "daily_quota"
        assert status["current_stage"] in {"daily_quota_met", "running_cycle", "idle"}
    finally:
        scheduler.stop()
        assert wait_for(lambda: not scheduler.status()["thread_alive"])


def test_market_hours_and_budget_guard(tmp_path) -> None:
    clock = Clock(datetime(2026, 12, 2, 8, 0, tzinfo=timezone.utc))
    scheduler = MiningScheduler(
        artifacts_dir=tmp_path,
        cycle_runner=fake_cycle,
        now_fn=clock,
        budget_limit_rmb=100.0,
    )
    assert scheduler._in_market_hours(clock.current) is False
    clock.current = datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc)
    assert scheduler._in_market_hours(clock.current) is True
    clock.current = datetime(2026, 12, 2, 16, 0, tzinfo=timezone.utc)
    assert scheduler._in_market_hours(clock.current) is False
    assert scheduler._seconds_until_market_open(clock.current) > 0

    usage_dir = tmp_path / "agent_runs"
    usage_dir.mkdir(parents=True, exist_ok=True)
    (usage_dir / "deepseek_usage.jsonl").write_text(json.dumps({"cost_rmb": 5.0}) + "\n", encoding="utf-8")
    guarded = MiningScheduler(
        artifacts_dir=tmp_path,
        cycle_runner=fake_cycle,
        now_fn=clock,
        budget_limit_rmb=1.0,
    )
    status = guarded.start("continuous")
    assert status["running"] is False
    assert "预算" in status["last_error"]
    assert guarded._thread is None


def test_missing_api_key_guard(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    scheduler = MiningScheduler(artifacts_dir=tmp_path, cycle_runner=run_mining_cycle)
    status = scheduler.start("continuous")
    assert status["running"] is False
    assert "DEEPSEEK_API_KEY" in status["last_error"]
    assert scheduler._thread is None
