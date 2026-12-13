"""Fitness arithmetic and feasibility gates.

BRAIN computes ``fitness = sharpe * sqrt(abs(returns) / max(turnover, 0.125))``.
That formula is the single most useful thing the system knows, because it makes
a family's fate decidable *before* spending simulations on it: once turnover
falls under the 0.125 floor, fitness depends only on Sharpe and returns, so a
low-return family needs a Sharpe that its own probes have never come close to.

Every function here is pure so the planner can evaluate thousands of candidates
without touching the platform.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

TURNOVER_FLOOR = 0.125
FITNESS_TARGET = 1.0
SHARPE_TARGET = 1.25
SUB_UNIVERSE_TARGET = 1.0

# Smoothing, window widening and decay each moved Sharpe by at most about 20%
# across every family measured so far. A family that needs more than this
# multiple of its best observed Sharpe to clear fitness is not worth repairing.
REPAIR_SHARPE_HEADROOM = 1.6

# Widening the ts_rank window is the only lever that raised Sharpe (1.24 -> 1.40
# on the news family). Smoothing and the NaN fill both lowered it. So a Sharpe
# near-miss is worth exactly one window attempt, and anything further below the
# gate is dead.
NEAR_MISS_SHARPE_RATIO = 0.85

PASS = "pass"
REPAIR = "repair"
KILL = "kill"

# A repair that leaves the required Sharpe unchanged, or pushes it up, has hit
# the family's ceiling. Anything inside this band counts as no progress.
PROGRESS_TOLERANCE = 0.03

SHARPE_NEAR_MISS = "sharpe_near_miss"


@dataclass(frozen=True)
class Observation:
    """The measured state of one simulated alpha."""

    sharpe: float
    returns: float
    turnover: float
    failing: tuple[str, ...] = ()
    sub_universe: float | None = None
    sub_universe_limit: float | None = None

    @classmethod
    def from_alpha(cls, alpha: dict[str, Any]) -> "Observation":
        metrics = alpha.get("metrics") or {}
        checks = alpha.get("checks") or []
        failing = tuple(
            str(check.get("name"))
            for check in checks
            if isinstance(check, dict) and check.get("result") == "FAIL"
        )
        sub_value = None
        sub_limit = None
        for check in checks:
            if isinstance(check, dict) and check.get("name") == "LOW_SUB_UNIVERSE_SHARPE":
                sub_value = _as_float(check.get("value"))
                sub_limit = _as_float(check.get("limit"))
        return cls(
            sharpe=_as_float(metrics.get("sharpe")) or 0.0,
            returns=abs(_as_float(metrics.get("returns")) or 0.0),
            turnover=_as_float(metrics.get("turnover")) or 0.0,
            failing=failing,
            sub_universe=sub_value,
            sub_universe_limit=sub_limit,
        )


@dataclass(frozen=True)
class Verdict:
    """Whether a family is worth another simulation, and why."""

    status: str
    reason: str
    required_sharpe: float | None = None
    observed_sharpe: float | None = None
    max_turnover: float | None = None
    blocking: tuple[str, ...] = field(default_factory=tuple)

    @property
    def feasible(self) -> bool:
        return self.status != KILL


def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def fitness(sharpe: float, returns: float, turnover: float) -> float:
    """Reproduce the platform's fitness for a simulated alpha."""
    if sharpe <= 0 or returns <= 0:
        return 0.0
    return sharpe * (abs(returns) / max(turnover, TURNOVER_FLOOR)) ** 0.5


def required_sharpe(returns: float, turnover: float, target: float = FITNESS_TARGET) -> float:
    """Sharpe needed to reach ``target`` fitness at the given returns and turnover."""
    if returns <= 0:
        return float("inf")
    return target / (abs(returns) / max(turnover, TURNOVER_FLOOR)) ** 0.5


def max_turnover(sharpe: float, returns: float, target: float = FITNESS_TARGET) -> float:
    """Highest turnover that still reaches ``target`` fitness. Below the floor means unreachable."""
    if sharpe <= 0 or returns <= 0:
        return 0.0
    return abs(returns) / (target / sharpe) ** 2


def best_case_fitness(sharpe: float, returns: float) -> float:
    """Fitness this alpha would reach if turnover were driven to the platform floor."""
    return fitness(sharpe, returns, TURNOVER_FLOOR)


def judge(observation: Observation, sharpe_target: float = SHARPE_TARGET) -> Verdict:
    """Decide whether to pass, repair or abandon a probed family.

    The order matters: Sharpe is checked first because no repair in the
    repertoire raises it, so a family that cannot reach the Sharpe gate on its
    own probes is dead regardless of what happens to turnover.
    """
    failing = set(observation.failing)

    if observation.sharpe < sharpe_target * NEAR_MISS_SHARPE_RATIO:
        return Verdict(
            status=KILL,
            reason=(
                f"Sharpe {observation.sharpe:.2f} is below {NEAR_MISS_SHARPE_RATIO:.2f}x the "
                f"{sharpe_target:.2f} gate, and no lever reaches that far"
            ),
            observed_sharpe=observation.sharpe,
            blocking=tuple(sorted(failing)),
        )

    if observation.sharpe < sharpe_target:
        return Verdict(
            status=REPAIR,
            reason=(
                f"Sharpe {observation.sharpe:.2f} is a near miss against {sharpe_target:.2f}; "
                "widening the ts_rank window is the only lever that raises Sharpe"
            ),
            observed_sharpe=observation.sharpe,
            blocking=(SHARPE_NEAR_MISS,) + tuple(sorted(failing)),
        )

    if "LOW_SUB_UNIVERSE_SHARPE" in failing:
        return Verdict(
            status=KILL,
            reason=(
                "sub-universe Sharpe cannot be rescued by settings; it needs a different overlay, "
                "which is a different mechanism rather than a repair"
            ),
            observed_sharpe=observation.sharpe,
            blocking=tuple(sorted(failing)),
        )

    need = required_sharpe(observation.returns, TURNOVER_FLOOR)
    headroom = need / observation.sharpe if observation.sharpe else float("inf")
    reachable_turnover = max_turnover(observation.sharpe, observation.returns)

    if "LOW_FITNESS" in failing:
        if headroom > REPAIR_SHARPE_HEADROOM:
            return Verdict(
                status=KILL,
                reason=(
                    f"needs Sharpe {need:.2f} at the turnover floor, which is {headroom:.2f}x its "
                    f"observed {observation.sharpe:.2f} and beyond what repairs deliver"
                ),
                required_sharpe=need,
                observed_sharpe=observation.sharpe,
                max_turnover=reachable_turnover,
                blocking=tuple(sorted(failing)),
            )
        return Verdict(
            status=REPAIR,
            reason=(
                f"needs Sharpe {need:.2f} at the turnover floor against an observed "
                f"{observation.sharpe:.2f}, a {headroom:.2f}x gap; turnover must fall from "
                f"{observation.turnover:.4f} toward {reachable_turnover:.4f}"
            ),
            required_sharpe=need,
            observed_sharpe=observation.sharpe,
            max_turnover=reachable_turnover,
            blocking=tuple(sorted(failing)),
        )

    if failing:
        return Verdict(
            status=REPAIR,
            reason=f"failing {', '.join(sorted(failing))} with Sharpe and fitness intact",
            required_sharpe=need,
            observed_sharpe=observation.sharpe,
            max_turnover=reachable_turnover,
            blocking=tuple(sorted(failing)),
        )

    return Verdict(
        status=PASS,
        reason="clears Sharpe, fitness and sub-universe",
        required_sharpe=need,
        observed_sharpe=observation.sharpe,
        max_turnover=reachable_turnover,
    )


IMPROVING = "improving"
STALLED = "stalled"
WORSENING = "worsening"


def repair_progress(before: Observation, after: Observation) -> tuple[str, str]:
    """Compare the Sharpe a family would need before and after a repair.

    The static gate cannot separate a family whose returns hold up under
    smoothing from one whose returns collapse, because both look reachable at
    the probe point. The second measurement can: if driving turnover down
    pushed the required Sharpe up, the family has no room left and further
    repairs only waste simulations.
    """
    need_before = required_sharpe(before.returns, TURNOVER_FLOOR)
    need_after = required_sharpe(after.returns, TURNOVER_FLOOR)
    if need_after == float("inf") or need_before == float("inf"):
        return WORSENING, "returns collapsed to zero under the repair"
    change = (need_after - need_before) / need_before
    if change < -PROGRESS_TOLERANCE:
        return (
            IMPROVING,
            f"required Sharpe fell {need_before:.3f} -> {need_after:.3f}, so the repair kept the signal",
        )
    if change > PROGRESS_TOLERANCE:
        return (
            WORSENING,
            f"required Sharpe rose {need_before:.3f} -> {need_after:.3f}; returns fell faster than turnover",
        )
    return (
        STALLED,
        f"required Sharpe held at {need_before:.3f} -> {need_after:.3f}, so this lever is exhausted",
    )
