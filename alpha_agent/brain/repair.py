"""The repair repertoire, expressed as parameter changes to a canonical shape.

Every winning alpha so far has the same skeleton::

    group_neutralize(rank(<sign>ts_rank(<signal>, <window>)), <group>)

so repairs are parameter moves on that skeleton rather than string surgery on
arbitrary expressions. Keeping it parametric is what makes the search auditable
and lets the controller bound its own effort: the lever list is finite, so a
family that survives all of it is either promoted or killed.

Proposing a genuinely different skeleton is deliberately out of scope here.
That is the one job left to the language model, because it is the one move a
parameter sweep cannot make.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any

DEFAULT_GROUP = "subindustry"
DEFAULT_WINDOW = 250
DEFAULT_DECAY = 8

SHAPE = "group_neutralize(rank({sign}ts_rank({signal}, {window})), {group})"

# Ordered by observed payoff per simulation. Widening the window beat extra
# smoothing, and extra smoothing beat raising decay, in every family measured.
NAN_FILL_WINDOWS = (20,)
SMOOTH_WINDOWS = (20,)
WINDOW_STEPS = (500, 750, 1000)
DECAY_STEPS = (16, 30)


@dataclass(frozen=True)
class Candidate:
    """One point in the shape space."""

    signal: str
    window: int = DEFAULT_WINDOW
    sign: int = -1
    group: str = DEFAULT_GROUP
    decay: int = DEFAULT_DECAY
    nan_filled: bool = False
    smooth: int = 0

    @property
    def expression(self) -> str:
        inner = self.signal
        if self.nan_filled:
            inner = f"if_else(is_nan({inner}), 0, {inner})"
        if self.smooth:
            inner = f"ts_mean({inner}, {self.smooth})"
        return SHAPE.format(
            sign="" if self.sign > 0 else "-",
            signal=inner,
            window=self.window,
            group=self.group,
        )

    def settings(self, base: dict[str, Any] | None = None) -> dict[str, Any]:
        settings = dict(base or default_settings())
        settings["decay"] = self.decay
        return settings

    def label(self) -> str:
        parts = [f"w{self.window}", f"d{self.decay}"]
        if self.nan_filled:
            parts.append("nanfill")
        if self.smooth:
            parts.append(f"m{self.smooth}")
        parts.append("neg" if self.sign < 0 else "pos")
        return "_".join(parts)

    @classmethod
    def parse(cls, expression: str, decay: int = DEFAULT_DECAY) -> "Candidate | None":
        """Recover the shape parameters from a canonical expression.

        Repairs have to start from the shape that was actually simulated. A
        planner that restarts every repair from a bare field re-proposes shapes
        the registry already holds, so it can never climb toward a winner.
        """
        outer = re.fullmatch(
            r"group_neutralize\(rank\((-?)ts_rank\((.+),\s*(\d+)\)\),\s*(\w+)\)",
            expression.strip(),
        )
        if not outer:
            return None
        sign_text, inner, window_text, group = outer.groups()
        nan_filled = False
        smooth = 0
        fill = re.fullmatch(r"if_else\(is_nan\((.+)\),\s*0,\s*\1\)", inner.strip())
        if fill:
            nan_filled = True
            inner = fill.group(1)
        mean = re.fullmatch(r"ts_mean\((.+),\s*(\d+)\)", inner.strip())
        if mean:
            smooth = int(mean.group(2))
            inner = mean.group(1)
            fill = re.fullmatch(r"if_else\(is_nan\((.+)\),\s*0,\s*\1\)", inner.strip())
            if fill:
                nan_filled = True
                inner = fill.group(1)
        return cls(
            signal=inner.strip(),
            window=int(window_text),
            sign=-1 if sign_text else 1,
            group=group,
            decay=decay,
            nan_filled=nan_filled,
            smooth=smooth,
        )


def default_settings() -> dict[str, Any]:
    return {
        "instrumentType": "EQUITY",
        "region": "USA",
        "universe": "TOP3000",
        "delay": 1,
        "decay": DEFAULT_DECAY,
        "neutralization": "MARKET",
        "truncation": 0.08,
        "pasteurization": "ON",
        "unitHandling": "VERIFY",
        "nanHandling": "OFF",
        "language": "FASTEXPR",
        "visualization": False,
        "startDate": "2019-01-01",
        "endDate": "2023-12-31",
        "testPeriod": "P1Y",
        "simulationMode": "FULL",
    }


def probe(signal: str, group: str = DEFAULT_GROUP) -> list[Candidate]:
    """The opening move for an untested field: both signs, proven shape."""
    return [
        Candidate(signal=signal, sign=-1, group=group),
        Candidate(signal=signal, sign=1, group=group),
    ]


@dataclass(frozen=True)
class Lever:
    """A named repair, with the reason it sits where it does in the order."""

    name: str
    rationale: str

    def apply(self, candidate: Candidate) -> list[Candidate]:
        raise NotImplementedError


@dataclass(frozen=True)
class NanFill(Lever):
    """Fixes CONCENTRATED_WEIGHT, and on event-driven fields also cuts turnover."""

    name: str = "nan_fill"
    rationale: str = (
        "the recorded repair for CONCENTRATED_WEIGHT; on a field that is null outside "
        "event days it also raised Sharpe 0.97 -> 1.41 while cutting turnover 1.21 -> 0.39"
    )

    def apply(self, candidate: Candidate) -> list[Candidate]:
        if candidate.nan_filled:
            return []
        return [replace(candidate, nan_filled=True)]


@dataclass(frozen=True)
class WidenWindow(Lever):
    """Cheapest fitness lever measured: 0.79 -> 0.99 at smoothing 20, decay 16."""

    name: str = "widen_window"
    rationale: str = (
        "lifting the ts_rank window took fitness 0.79 -> 0.99 -> 0.97 across 250/500/750, "
        "beating both extra smoothing and higher decay"
    )

    def apply(self, candidate: Candidate) -> list[Candidate]:
        # Finer steps than 250 -> 500 -> 750: at decay 16 on the news family,
        # window 250 passed sub-universe but missed fitness, and window 500
        # cleared fitness but missed sub-universe by 0.03. The feasible point can
        # sit between two coarse steps, so offer the next step and its midpoint.
        steps = [window for window in WINDOW_STEPS if window > candidate.window]
        if not steps:
            return []
        nearest = steps[0]
        midpoint = int((candidate.window + nearest) / 2)
        windows = [nearest]
        if candidate.window < midpoint < nearest:
            windows.append(midpoint)
        return [replace(candidate, window=window) for window in windows]


@dataclass(frozen=True)
class Smooth(Lever):
    """Cuts turnover inside the expression, which the decay setting cannot do."""

    name: str = "smooth"
    rationale: str = (
        "decay could not smooth a fast leg; wrapping the signal in ts_mean cut turnover "
        "1.21 -> 0.10, at the cost of returns that the window lever then recovered"
    )

    def apply(self, candidate: Candidate) -> list[Candidate]:
        return [replace(candidate, smooth=window) for window in SMOOTH_WINDOWS]


@dataclass(frozen=True)
class RaiseDecay(Lever):
    """Last resort: it lowered fitness everywhere it was tried against window widening."""

    name: str = "raise_decay"
    rationale: str = (
        "decay 30 at window 500 gave fitness 0.95 where decay 8 gave 1.01, so it is tried last"
    )

    def apply(self, candidate: Candidate) -> list[Candidate]:
        return [
            replace(candidate, decay=decay)
            for decay in DECAY_STEPS
            if decay > candidate.decay
        ][:1]


LEVERS: tuple[Lever, ...] = (NanFill(), WidenWindow(), Smooth(), RaiseDecay())

# Failing these means the field's null handling is distorting the measurement
# itself, so the raw probe cannot be judged. On an event-driven field the fill
# raised Sharpe 0.97 -> 1.41 and cut turnover 1.21 -> 0.39, which is a
# measurement fix rather than a repair.
MEASUREMENT_FAILURES = frozenset({"CONCENTRATED_WEIGHT", "HIGH_TURNOVER"})


def measurement_fix(candidate: Candidate, failing: tuple[str, ...]) -> Candidate | None:
    """Re-measure with the NaN fill before drawing any conclusion, or None if not needed."""
    if candidate.nan_filled:
        return None
    if not MEASUREMENT_FAILURES & set(failing):
        return None
    return replace(candidate, nan_filled=True)


def repair_plan(
    candidate: Candidate,
    failing: tuple[str, ...],
    tried: set[str] | None = None,
) -> list[tuple[Lever, Candidate]]:
    """Levers worth spending a simulation on, in payoff order.

    Only levers that address an observed failure are proposed, so a clean alpha
    is never perturbed. ``tried`` holds labels already simulated, which is what
    stops the controller circling.

    A Sharpe near-miss restricts the plan to window widening, because that is
    the only lever observed to raise Sharpe; smoothing or filling a near-miss
    pushes it further from the gate.
    """
    tried = tried or set()
    failing_set = set(failing)
    near_miss = "sharpe_near_miss" in failing_set
    plan: list[tuple[Lever, Candidate]] = []
    for lever in LEVERS:
        if near_miss and lever.name != "widen_window":
            continue
        if lever.name == "nan_fill" and "CONCENTRATED_WEIGHT" not in failing_set:
            continue
        if lever.name == "smooth" and not failing_set & {"HIGH_TURNOVER", "LOW_FITNESS"}:
            continue
        if lever.name == "widen_window" and not failing_set & {"HIGH_TURNOVER", "LOW_FITNESS", "sharpe_near_miss"}:
            continue
        if lever.name == "raise_decay" and not failing_set & {"HIGH_TURNOVER", "LOW_FITNESS"}:
            continue
        for next_candidate in lever.apply(candidate):
            if next_candidate.label() in tried:
                continue
            plan.append((lever, next_candidate))
    return plan
