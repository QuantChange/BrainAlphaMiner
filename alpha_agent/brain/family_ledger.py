"""Persistent per-field state, so the search survives a restart and never repeats itself.

The registry records what was simulated but not what was *concluded*. Without
that second thing the system re-explores fields it already ruled out, which is
most of what makes an unattended loop expensive. This ledger is the memory of
conclusions: which fields were probed, which were killed and why, and which
produced something worth keeping.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from alpha_agent.brain.store import BRAIN_ROOT

FAMILY_LEDGER_PATH = BRAIN_ROOT / "family_ledger.json"

UNTESTED = "untested"
PROBED = "probed"
KILLED = "killed"
PROMOTED = "promoted"


@dataclass
class FieldState:
    field_id: str
    category: str = ""
    status: str = PROBED
    reason: str = ""
    alpha_ids: list[str] = field(default_factory=list)
    tried_labels: list[str] = field(default_factory=list)
    best_sharpe: float | None = None
    best_fitness: float | None = None
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FieldState":
        known = {key: payload.get(key) for key in cls.__dataclass_fields__}
        known["alpha_ids"] = list(known.get("alpha_ids") or [])
        known["tried_labels"] = list(known.get("tried_labels") or [])
        return cls(**known)  # type: ignore[arg-type]


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class FamilyLedger:
    def __init__(self, fields: dict[str, FieldState] | None = None) -> None:
        self.fields: dict[str, FieldState] = fields or {}

    @classmethod
    def load(cls, path: Path = FAMILY_LEDGER_PATH) -> "FamilyLedger":
        if not path.exists():
            return cls()
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw = payload.get("fields") if isinstance(payload, dict) else None
        if not isinstance(raw, dict):
            return cls()
        return cls({key: FieldState.from_dict(value) for key, value in raw.items()})

    def save(self, path: Path = FAMILY_LEDGER_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "updated_at": _now(),
            "count": len(self.fields),
            "fields": {key: value.to_dict() for key, value in sorted(self.fields.items())},
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
        return path

    def get(self, field_id: str) -> FieldState | None:
        return self.fields.get(field_id)

    def state(self, field_id: str, category: str = "") -> FieldState:
        existing = self.fields.get(field_id)
        if existing is not None:
            if category and not existing.category:
                existing.category = category
            return existing
        created = FieldState(field_id=field_id, category=category)
        self.fields[field_id] = created
        return created

    def record_trial(
        self,
        field_id: str,
        alpha_id: str,
        label: str,
        sharpe: float,
        fitness: float | None,
        category: str = "",
    ) -> FieldState:
        entry = self.state(field_id, category)
        if alpha_id and alpha_id not in entry.alpha_ids:
            entry.alpha_ids.append(alpha_id)
        if label and label not in entry.tried_labels:
            entry.tried_labels.append(label)
        if entry.best_sharpe is None or sharpe > entry.best_sharpe:
            entry.best_sharpe = sharpe
            entry.best_fitness = fitness
        if entry.status == UNTESTED:
            entry.status = PROBED
        entry.updated_at = _now()
        return entry

    def kill(self, field_id: str, reason: str, category: str = "") -> FieldState:
        entry = self.state(field_id, category)
        entry.status = KILLED
        entry.reason = reason
        entry.updated_at = _now()
        return entry

    def promote(self, field_id: str, alpha_id: str, reason: str = "", category: str = "") -> FieldState:
        entry = self.state(field_id, category)
        entry.status = PROMOTED
        entry.reason = reason or entry.reason
        if alpha_id and alpha_id not in entry.alpha_ids:
            entry.alpha_ids.append(alpha_id)
        entry.updated_at = _now()
        return entry

    def tried(self, field_id: str) -> set[str]:
        entry = self.fields.get(field_id)
        return set(entry.tried_labels) if entry else set()

    def killed(self) -> dict[str, FieldState]:
        return {key: value for key, value in self.fields.items() if value.status == KILLED}

    def promoted(self) -> dict[str, FieldState]:
        return {key: value for key, value in self.fields.items() if value.status == PROMOTED}

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for entry in self.fields.values():
            counts[entry.status] = counts.get(entry.status, 0) + 1
        return {
            "fields": len(self.fields),
            "by_status": dict(sorted(counts.items())),
            "promoted": sorted(self.promoted()),
        }


def build_ledger_from_registry(
    registry: dict[str, Any],
    catalog: dict[str, Any],
    signal_fields: Any,
    shape_label: Any = None,
    path: Path = FAMILY_LEDGER_PATH,
) -> FamilyLedger:
    """Seed the ledger from everything already simulated, without conclusions.

    A trial is registered under every signal field it reads, because a
    two-field expression makes both fields no longer untested. The shape label
    is what lets the repair planner see which parameter combinations are
    already spent; recording the alpha id instead would make every shape look
    untried.

    Nothing is marked killed or promoted: those are judgements the feasibility
    gate has to make, not facts the registry already holds.
    """
    ledger = FamilyLedger.load(path)
    by_id = {
        str(entry.get("id")): entry
        for entry in catalog.get("fields", [])
        if isinstance(entry, dict) and entry.get("id")
    }
    for alpha in registry.get("alphas", []):
        if not isinstance(alpha, dict):
            continue
        expression = str(alpha.get("expression") or "")
        if not expression:
            continue
        fields = signal_fields(expression) or []
        # The platform rewrites some field names, so the expression it stores can
        # read a different field from the one that was actually probed. A trial
        # belongs to both, otherwise the submitted field stays untested forever
        # and gets probed again every cycle.
        submitted = str(alpha.get("submitted_expression") or "")
        if submitted and submitted != expression:
            for field_id in signal_fields(submitted) or []:
                if field_id not in fields:
                    fields.append(field_id)
        if not fields:
            continue
        metrics = alpha.get("metrics") or {}
        try:
            sharpe_value = float(metrics.get("sharpe"))
        except (TypeError, ValueError):
            continue
        try:
            fitness_value = float(metrics.get("fitness"))
        except (TypeError, ValueError):
            fitness_value = None
        alpha_id = str(alpha.get("id") or "")
        label = alpha_id
        if shape_label is not None:
            recovered = shape_label(expression, alpha)
            if recovered:
                label = recovered
        for field_id in fields:
            entry = by_id.get(field_id)
            ledger.record_trial(
                field_id=field_id,
                alpha_id=alpha_id,
                label=label,
                sharpe=sharpe_value,
                fitness=fitness_value,
                category=str((entry or {}).get("category") or ""),
            )
    return ledger
