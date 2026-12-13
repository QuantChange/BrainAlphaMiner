from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from alpha_agent.brain.hashing import BRAIN_ROOT, canonical_expression, expression_hash

LINEAGE_PATH = BRAIN_ROOT / "lineage.json"
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(?![A-Za-z0-9_])")


def expression_skeleton(expression: str) -> str:
    return NUMBER_RE.sub("#", canonical_expression(expression))


class LineageGraph:
    def __init__(self, nodes: dict[str, dict[str, Any]] | None = None, edges: list[dict[str, Any]] | None = None):
        self.nodes: dict[str, dict[str, Any]] = nodes or {}
        self.edges: list[dict[str, Any]] = edges or []

    @classmethod
    def load(cls, path: Path = LINEAGE_PATH) -> "LineageGraph":
        if not path.exists():
            return cls()
        payload = json.loads(path.read_text(encoding="utf-8"))
        nodes = payload.get("nodes", {}) if isinstance(payload, dict) else {}
        edges = payload.get("edges", []) if isinstance(payload, dict) else []
        return cls(nodes if isinstance(nodes, dict) else {}, edges if isinstance(edges, list) else [])

    def save(self, path: Path = LINEAGE_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "nodes": self.nodes,
            "edges": self.edges,
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
        return path

    def add_node(self, alpha: dict[str, Any]) -> None:
        alpha_id = str(alpha.get("id") or "")
        if not alpha_id:
            return
        self.nodes[alpha_id] = {
            "id": alpha_id,
            "name": alpha.get("name") or "",
            "family": alpha.get("family") or alpha.get("category") or "",
            "expression": alpha.get("expression") or "",
            "expression_hash": expression_hash(str(alpha.get("expression") or "")),
            "status": alpha.get("status"),
            "parent_ids": sorted(self.parents(alpha_id)),
        }

    def add_edge(self, parent_id: str, child_id: str, mutation: dict[str, Any] | None = None, source: str = "explicit") -> bool:
        parent_id, child_id = str(parent_id), str(child_id)
        if not parent_id or not child_id or parent_id == child_id:
            return False
        if parent_id not in self.nodes or child_id not in self.nodes:
            return False
        for edge in self.edges:
            if edge.get("parent") == parent_id and edge.get("child") == child_id:
                return False
        self.edges.append(
            {
                "parent": parent_id,
                "child": child_id,
                "mutation": mutation or {},
                "source": source,
            }
        )
        self.nodes[child_id]["parent_ids"] = sorted(self.parents(child_id))
        return True

    def parents(self, alpha_id: str) -> list[str]:
        return [str(edge["parent"]) for edge in self.edges if edge.get("child") == alpha_id]

    def children(self, alpha_id: str) -> list[str]:
        return [str(edge["child"]) for edge in self.edges if edge.get("parent") == alpha_id]

    def ancestors(self, alpha_id: str) -> list[str]:
        seen: set[str] = set()
        stack = list(self.parents(alpha_id))
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            stack.extend(self.parents(current))
        return sorted(seen)

    def descendants(self, alpha_id: str) -> list[str]:
        seen: set[str] = set()
        stack = list(self.children(alpha_id))
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            stack.extend(self.children(current))
        return sorted(seen)

    def merge_registry(self, registry: dict[str, Any]) -> None:
        for alpha in registry.get("alphas", []):
            if isinstance(alpha, dict):
                self.add_node(alpha)

    def link_jobs(self, jobs: list[dict[str, Any]], alpha_by_expression: dict[str, str]) -> int:
        linked = 0
        base_by_family: dict[str, str] = {}
        for job in jobs:
            if job.get("kind") != "base":
                continue
            alpha_id = alpha_by_expression.get(canonical_expression(str(job.get("expression") or "")))
            if alpha_id:
                base_by_family[str(job.get("job_id", "")).split("__base")[0]] = alpha_id
        for job in jobs:
            if job.get("kind") != "variant":
                continue
            family = str(job.get("job_id", "")).split("__variant")[0]
            parent_id = base_by_family.get(family)
            child_id = alpha_by_expression.get(canonical_expression(str(job.get("expression") or "")))
            if parent_id and child_id and self.add_edge(parent_id, child_id, job.get("changes") or {}, source="job"):
                linked += 1
        return linked

    def infer_skeleton_edges(self, registry: dict[str, Any]) -> int:
        """Link expressions with the same numeric skeleton to an explicit root.

        This is deliberately conservative: it only links expressions whose
        operator/field structure is identical and whose numeric tokens differ.
        """
        groups: dict[str, list[dict[str, Any]]] = {}
        for alpha in registry.get("alphas", []):
            if isinstance(alpha, dict) and alpha.get("id"):
                groups.setdefault(expression_skeleton(str(alpha.get("expression") or "")), []).append(alpha)
        linked = 0
        for items in groups.values():
            if len(items) < 2:
                continue
            root = next((item for item in items if item.get("status") == "ACTIVE"), items[0])
            for item in items:
                if item is root:
                    continue
                changes = {
                    "skeleton": expression_skeleton(str(item.get("expression") or "")),
                    "root_expression": root.get("expression"),
                }
                if self.add_edge(str(root["id"]), str(item["id"]), changes, source="skeleton"):
                    linked += 1
        return linked

    def summary(self) -> dict[str, Any]:
        return {
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "roots": sum(1 for node_id in self.nodes if not self.parents(node_id)),
            "leaves": sum(1 for node_id in self.nodes if not self.children(node_id)),
            "max_ancestors": max((len(self.ancestors(node_id)) for node_id in self.nodes), default=0),
        }

    def to_dict(self) -> dict[str, Any]:
        return {"nodes": self.nodes, "edges": self.edges}


def load_or_build_lineage(registry: dict[str, Any], path: Path = LINEAGE_PATH) -> LineageGraph:
    graph = LineageGraph.load(path)
    graph.merge_registry(registry)
    return graph
