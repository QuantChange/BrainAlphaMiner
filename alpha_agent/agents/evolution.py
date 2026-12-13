from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from alpha_agent.agents.factor_agent import (
    IC_TSTAT_99,
    MAX_ALPHA191_CORR,
    build_factor_panels,
    evaluate_candidates,
    parse_candidates,
)
from alpha_agent.data.loader import ResearchData
from alpha_agent.factors.alpha191 import Alpha191Library, build_alpha191_library
from alpha_agent.factors.ast_features import FrequentSubtreeTracker, ast_similarity
from alpha_agent.factors.exposure import build_style_exposures


@dataclass
class FactorNode:
    node_id: int
    expression: str
    hypothesis: str
    family: str
    rationale: str
    parent_id: int | None
    metrics: dict[str, Any]
    status: str
    visits: int = 0
    children: list[int] = field(default_factory=list)

    @property
    def value(self) -> float:
        if self.status != "accepted":
            return 0.0
        score = float(self.metrics.get("score", 0.0))
        return 1.0 / (1.0 + math.exp(-score))


def build_mutation_messages(
    parent: FactorNode,
    n_candidates: int = 3,
    feedback: str | None = None,
    forbidden_subtrees: list[str] | None = None,
) -> list[dict[str, str]]:
    system = (
        "You are a quantitative research agent performing evolutionary factor search. "
        "Mutate the parent factor to improve top-50 long-only excess Sharpe versus an equal-weight market, "
        "while controlling turnover and complexity. Candidates must target a 99% two-sided IC t-test, "
        "strictly monotonic five-bucket forward returns, and low correlation with common Alpha191-style factors. "
        "Use only whitelisted fields and operators. "
        "Avoid the parent expression, exact duplicates, and the forbidden structural motifs. Return JSON only."
    )
    metrics = parent.metrics
    forbidden_text = ", ".join(forbidden_subtrees or []) or "None"
    user = f"""
Parent expression:
{parent.expression}

Parent hypothesis:
{parent.hypothesis}

Parent validation metrics:
- IC: {metrics.get('valid_ic', 0):.4f}
- RankIC: {metrics.get('valid_rank_ic', 0):.4f}
- ICIR: {metrics.get('valid_icir', 0):.4f}
- IC t-stat: {metrics.get('valid_ic_tstat', 0):.3f} (99% two-sided threshold {IC_TSTAT_99:.3f})
- Five-bucket monotonic: {metrics.get('valid_quintile_monotonic', False)}
- Alpha191 max correlation: {metrics.get('alpha191_max_corr', 0):.3f} (top: {metrics.get('alpha191_top_name', '')}, limit {MAX_ALPHA191_CORR:.2f})
- Top-50 excess annualized: {metrics.get('valid_top50_excess_ann', 0):.4f}
- Top-50 excess Sharpe: {metrics.get('valid_top50_excess_sharpe', 0):.4f}
- Top-50 excess hit rate: {metrics.get('valid_top50_excess_hit', 0):.4f}
- Complexity: {metrics.get('complexity', 0)}
- Rejection reason: {metrics.get('reason', '')}

Forbidden frequent structural motifs:
{forbidden_text}

Prior feedback:
{feedback or 'No additional feedback.'}

Generate {n_candidates} mutated candidates. Prefer one or two targeted changes over a full rewrite.
Return:
{{"candidates": [{{"hypothesis": "...", "expression": "...", "family": "...", "rationale": "..."}}]}}
"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _normalize_expression(expression: str) -> str:
    return re.sub(r"\s+", "", expression)


def _jsonable(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    return value


class FactorEvolutionSearch:
    def __init__(
        self,
        client: Any,
        data: ResearchData,
        output_dir: Path,
        top_k: int = 50,
        train_end: str = "2019-12-31",
        valid_start: str = "2020-01-01",
        valid_end: str = "2024-12-31",
        neutralize: bool = False,
        sector_map: pd.DataFrame | None = None,
        exploration_weight: float = 1.2,
        screen_alpha191: bool = True,
        alpha191_library: Alpha191Library | None = None,
        alpha191_cache_dir: Path | None = None,
        min_ic_tstat: float = IC_TSTAT_99,
        max_alpha191_corr: float = MAX_ALPHA191_CORR,
    ) -> None:
        self.client = client
        self.data = data
        self.output_dir = output_dir
        self.top_k = top_k
        self.train_end = train_end
        self.valid_start = valid_start
        self.valid_end = valid_end
        self.neutralize = neutralize
        self.sector_map = sector_map
        self.exploration_weight = exploration_weight
        self.panels = build_factor_panels(data)
        self.exposures = build_style_exposures(data) if neutralize else None
        self.alpha191_library = alpha191_library
        if self.alpha191_library is None and screen_alpha191:
            self.alpha191_library = build_alpha191_library(
                self.panels,
                valid_start,
                valid_end,
                cache_dir=alpha191_cache_dir or (output_dir.parent / "alpha191_cache"),
            )
        self.min_ic_tstat = min_ic_tstat
        self.max_alpha191_corr = max_alpha191_corr
        self.nodes: dict[int, FactorNode] = {}
        self.total_visits = 0
        self.seen_expressions: set[str] = set()
        self.tree_tracker = FrequentSubtreeTracker()

    def _evaluate(self, candidates: list[dict[str, str]]) -> pd.DataFrame:
        return evaluate_candidates(
            candidates,
            self.panels,
            self.train_end,
            self.valid_start,
            self.valid_end,
            exposures=self.exposures,
            sector_map=self.sector_map,
            neutralize=self.neutralize,
            alpha191_library=self.alpha191_library,
            min_ic_tstat=self.min_ic_tstat,
            max_alpha191_corr=self.max_alpha191_corr,
        )

    def add_seeds(self, seeds: list[dict[str, str]]) -> None:
        evaluation = self._evaluate(seeds)
        for record in evaluation.to_dict("records"):
            expression = str(record["expression"])
            normalized = _normalize_expression(expression)
            if normalized in self.seen_expressions:
                continue
            record["ast_novelty"] = self.tree_tracker.novelty(expression)
            record["max_ast_similarity"] = 0.0
            node = FactorNode(
                node_id=len(self.nodes),
                expression=expression,
                hypothesis=str(record.get("hypothesis", "")),
                family=str(record.get("family", "")),
                rationale=str(record.get("rationale", "")),
                parent_id=None,
                metrics={key: _jsonable(value) for key, value in record.items()},
                status=str(record["status"]),
            )
            self.nodes[node.node_id] = node
            self.seen_expressions.add(normalized)
            self.tree_tracker.add(expression)

    def _select_parent(self) -> FactorNode:
        accepted = [node for node in self.nodes.values() if node.status == "accepted"]
        if not accepted:
            return min(self.nodes.values(), key=lambda node: node.node_id)
        log_total = math.log(max(2, self.total_visits))
        return max(
            accepted,
            key=lambda node: node.value + self.exploration_weight * math.sqrt(log_total / max(1, node.visits)),
        )

    def _backpropagate(self, node: FactorNode) -> None:
        current = node
        while True:
            current.visits += 1
            self.total_visits += 1
            if current.parent_id is None:
                break
            current = self.nodes[current.parent_id]

    def expand(self, parent: FactorNode, n_candidates: int, feedback: str | None = None) -> list[FactorNode]:
        forbidden = self.tree_tracker.forbidden()
        messages = build_mutation_messages(parent, n_candidates, feedback, forbidden)
        content, _ = self.client.chat(messages, temperature=0.8, max_tokens=3000, json_mode=True, thinking=False)
        raw_candidates = parse_candidates(content)
        candidates = [item for item in raw_candidates if _normalize_expression(item["expression"]) not in self.seen_expressions]
        if not candidates:
            return []
        evaluation = self._evaluate(candidates)
        added: list[FactorNode] = []
        existing = [node.expression for node in self.nodes.values()]
        for record in evaluation.to_dict("records"):
            expression = str(record["expression"])
            normalized = _normalize_expression(expression)
            if normalized in self.seen_expressions:
                continue
            max_similarity = max((ast_similarity(expression, other) for other in existing), default=0.0)
            novelty = self.tree_tracker.novelty(expression)
            record["ast_novelty"] = novelty
            record["max_ast_similarity"] = max_similarity
            if max_similarity >= 0.98:
                record["status"] = "rejected"
                record["reason"] = "too similar to an existing factor"
            elif record["status"] == "accepted":
                record["score"] = float(record.get("score", 0.0)) - 0.1 * (1.0 - novelty)
            node = FactorNode(
                node_id=len(self.nodes),
                expression=expression,
                hypothesis=str(record.get("hypothesis", "")),
                family=str(record.get("family", "")),
                rationale=str(record.get("rationale", "")),
                parent_id=parent.node_id,
                metrics={key: _jsonable(value) for key, value in record.items()},
                status=str(record["status"]),
            )
            self.nodes[node.node_id] = node
            parent.children.append(node.node_id)
            self.seen_expressions.add(normalized)
            self.tree_tracker.add(expression)
            existing.append(expression)
            added.append(node)
        return added

    def run(self, seeds: list[dict[str, str]], iterations: int, candidates_per_expansion: int = 3) -> dict[str, Any]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.add_seeds(seeds)
        for _ in range(iterations):
            parent = self._select_parent()
            children = self.expand(parent, candidates_per_expansion)
            for child in children:
                self._backpropagate(child)
            if not children:
                self._backpropagate(parent)

        records = []
        for node in self.nodes.values():
            record = dict(node.metrics)
            record.update({"node_id": node.node_id, "parent_id": node.parent_id, "visits": node.visits})
            records.append(record)
        evaluation = pd.DataFrame(records)
        if "score" not in evaluation.columns:
            evaluation["score"] = 0.0
        evaluation = evaluation.sort_values("score", ascending=False, na_position="last")
        evaluation.to_csv(self.output_dir / "evolution_evaluation.csv", index=False)
        tree = {
            "nodes": [
                {
                    "node_id": node.node_id,
                    "parent_id": node.parent_id,
                    "expression": node.expression,
                    "family": node.family,
                    "status": node.status,
                    "score": node.metrics.get("score"),
                    "visits": node.visits,
                    "children": node.children,
                    "metrics": node.metrics,
                }
                for node in self.nodes.values()
            ],
            "total_visits": self.total_visits,
        }
        (self.output_dir / "evolution_tree.json").write_text(json.dumps(tree, indent=2, ensure_ascii=False), encoding="utf-8")
        accepted = evaluation[evaluation["status"] == "accepted"]
        best = accepted.iloc[0].to_dict() if not accepted.empty else {}
        summary = {
            "n_nodes": len(self.nodes),
            "n_accepted": int((evaluation["status"] == "accepted").sum()),
            "total_visits": self.total_visits,
            "forbidden_subtrees": self.tree_tracker.forbidden(),
            "best": {key: _jsonable(value) for key, value in best.items()},
        }
        (self.output_dir / "evolution_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary
