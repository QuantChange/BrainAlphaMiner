from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from alpha_agent.brain.agent import propose_brain_candidates
from alpha_agent.brain.allocator import rank_candidates
from alpha_agent.brain.failure_memory import build_failure_memory, memory_feedback, save_failure_memory
from alpha_agent.brain.fields import load_catalog
from alpha_agent.brain.mutation import generate_mechanism_mutations
from alpha_agent.brain.store import BRAIN_ROOT, load_registry
from alpha_agent.brain.success_memory import build_success_memory, save_success_memory, success_feedback
from alpha_agent.brain.verifier import verify_candidates


def build_iteration_candidates(
    client: Any,
    registry: dict[str, Any] | None = None,
    n_candidates: int = 8,
    include_mutations: bool = True,
    max_mutations: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    registry = registry or load_registry()
    memory = build_failure_memory(registry)
    success = build_success_memory(registry)
    save_success_memory(success)
    feedback = memory_feedback(memory) + "\n\n" + success_feedback(success)
    llm_candidates: list[dict[str, Any]] = []
    try:
        llm_candidates, _ = propose_brain_candidates(client, n_candidates=n_candidates, feedback=feedback)
    except Exception:  # noqa: BLE001 - deterministic mutations remain available
        llm_candidates = []
    mutation_candidates = (
        generate_mechanism_mutations(max_candidates=max_mutations, catalog=load_catalog())
        if include_mutations
        else []
    )
    combined = llm_candidates + mutation_candidates
    verified = verify_candidates(combined, registry=registry, allow_existing=True, catalog=load_catalog())
    valid = [candidate for candidate in verified if candidate["verification"]["passed"]]
    ranked = rank_candidates(valid, registry)
    return ranked, memory



def write_iteration_plan(
    candidates: list[dict[str, Any]],
    memory: dict[str, Any],
    output_path: Path | None = None,
) -> Path:
    output = output_path or BRAIN_ROOT / "iterations" / f"iteration_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "failure_memory": memory,
        "candidates": candidates,
        "next_step": "Run BRAIN base simulations for candidates, import results, then rebuild failure memory.",
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def save_memory(registry: dict[str, Any]) -> dict[str, Any]:
    memory = build_failure_memory(registry)
    save_failure_memory(memory)
    return memory
