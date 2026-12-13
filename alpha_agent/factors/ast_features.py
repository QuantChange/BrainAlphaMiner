from __future__ import annotations

import ast
from collections import Counter

from alpha_agent.factors.dsl import FIELDS


def _canonical(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Constant):
        return "#"
    if isinstance(node, ast.UnaryOp):
        return f"({type(node.op).__name__}{_canonical(node.operand)})"
    if isinstance(node, ast.BinOp):
        return f"({_canonical(node.left)}{type(node.op).__name__}{_canonical(node.right)})"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        args = ",".join(_canonical(argument) for argument in node.args)
        return f"{node.func.id}({args})"
    if isinstance(node, ast.Expression):
        return _canonical(node.body)
    return type(node).__name__


def subtree_signatures(expression: str, min_nodes: int = 3) -> set[str]:
    tree = ast.parse(expression, mode="eval")
    signatures: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Expression):
            continue
        size = sum(1 for _ in ast.walk(node))
        if size >= min_nodes:
            signatures.add(_canonical(node))
    return signatures


def root_genes(expression: str, min_nodes: int = 3) -> set[str]:
    tree = ast.parse(expression, mode="eval")
    genes: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Expression):
            continue
        size = sum(1 for _ in ast.walk(node))
        if size < min_nodes:
            continue
        names = {child.id for child in ast.walk(node) if isinstance(child, ast.Name) and child.id in FIELDS}
        if names:
            genes.add(_canonical(node))
    return genes


def ast_similarity(left: str, right: str) -> float:
    left_set = subtree_signatures(left)
    right_set = subtree_signatures(right)
    if not left_set and not right_set:
        return 1.0
    return len(left_set & right_set) / max(1, len(left_set | right_set))


class FrequentSubtreeTracker:
    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self.n_expressions = 0

    def add(self, expression: str) -> None:
        self.counts.update(root_genes(expression))
        self.n_expressions += 1

    def forbidden(self, top_k: int = 8, min_count: int = 3) -> list[str]:
        candidates = [(signature, count) for signature, count in self.counts.items() if count >= min_count]
        candidates.sort(key=lambda item: (-item[1], item[0]))
        return [signature for signature, _ in candidates[:top_k]]

    def novelty(self, expression: str) -> float:
        current = root_genes(expression)
        if not current or not self.counts:
            return 1.0
        overlap = sum(self.counts[signature] for signature in current) / (self.n_expressions * len(current))
        return max(0.0, 1.0 - overlap)
