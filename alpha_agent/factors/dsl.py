from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

FIELDS = {"open", "high", "low", "close", "adjclose", "volume", "vwap", "returns"}


@dataclass(frozen=True)
class ParsedFactor:
    expression: str
    tree: ast.AST
    fields: tuple[str, ...]
    operators: tuple[str, ...]
    complexity: int


def _rank(value: pd.DataFrame) -> pd.DataFrame:
    return value.rank(axis=1, pct=True) - 0.5


def _zscore(value: pd.DataFrame) -> pd.DataFrame:
    std = value.std(axis=1).replace(0, np.nan)
    return value.sub(value.mean(axis=1), axis=0).div(std, axis=0)


def _delay(value: pd.DataFrame, window: int) -> pd.DataFrame:
    return value.shift(int(window))


def _delta(value: pd.DataFrame, window: int) -> pd.DataFrame:
    return value - value.shift(int(window))


def _rolling(value: pd.DataFrame, window: int, operation: str) -> pd.DataFrame:
    rolling = value.rolling(int(window), min_periods=max(1, int(window) // 2))
    if operation == "mean":
        return rolling.mean()
    if operation == "std":
        return rolling.std()
    if operation == "sum":
        return rolling.sum()
    if operation == "min":
        return rolling.min()
    if operation == "max":
        return rolling.max()
    if operation == "cov":
        raise ValueError("cov requires two arguments")
    if operation == "corr":
        raise ValueError("corr requires two arguments")
    raise ValueError(f"Unknown rolling operation: {operation}")


def _corr(left: pd.DataFrame, right: pd.DataFrame, window: int) -> pd.DataFrame:
    return left.rolling(int(window), min_periods=max(1, int(window) // 2)).corr(right)


def _cov(left: pd.DataFrame, right: pd.DataFrame, window: int) -> pd.DataFrame:
    return left.rolling(int(window), min_periods=max(1, int(window) // 2)).cov(right)


def _sign(value: pd.DataFrame) -> pd.DataFrame:
    return np.sign(value)


def _log(value: pd.DataFrame) -> pd.DataFrame:
    return np.log(value.where(value > 0))


OPERATORS: dict[str, Callable[..., pd.DataFrame]] = {
    "rank": _rank,
    "zscore": _zscore,
    "delay": _delay,
    "delta": _delta,
    "mean": lambda value, window: _rolling(value, window, "mean"),
    "std": lambda value, window: _rolling(value, window, "std"),
    "sum": lambda value, window: _rolling(value, window, "sum"),
    "min": lambda value, window: _rolling(value, window, "min"),
    "max": lambda value, window: _rolling(value, window, "max"),
    "corr": _corr,
    "cov": _cov,
    "abs": lambda value: value.abs(),
    "log": _log,
    "sign": _sign,
}

ALLOWED_NODES = {
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.USub,
    ast.UAdd,
}


def parse_factor(expression: str, max_nodes: int = 80) -> ParsedFactor:
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Factor expression must be a non-empty string")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid factor syntax: {exc.msg}") from exc

    nodes = list(ast.walk(tree))
    if len(nodes) > max_nodes:
        raise ValueError(f"Factor is too complex: {len(nodes)} nodes")
    for node in nodes:
        if type(node) not in ALLOWED_NODES:
            raise ValueError(f"Disallowed syntax: {type(node).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in OPERATORS:
                raise ValueError("Only whitelisted factor operators are allowed")
            if node.keywords:
                raise ValueError("Keyword arguments are not allowed")
            expected = {
                "rank": 1,
                "zscore": 1,
                "delay": 2,
                "delta": 2,
                "mean": 2,
                "std": 2,
                "sum": 2,
                "min": 2,
                "max": 2,
                "corr": 3,
                "cov": 3,
                "abs": 1,
                "log": 1,
                "sign": 1,
            }[node.func.id]
            if len(node.args) != expected:
                raise ValueError(f"{node.func.id} expects {expected} arguments")
        if isinstance(node, ast.Name) and node.id not in FIELDS and node.id not in OPERATORS:
            raise ValueError(f"Unknown name: {node.id}")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            raise ValueError("Only numeric constants are allowed")

    fields = tuple(sorted({node.id for node in nodes if isinstance(node, ast.Name) and node.id in FIELDS}))
    operators = tuple(sorted({node.func.id for node in nodes if isinstance(node, ast.Call)}))
    return ParsedFactor(expression, tree, fields, operators, len(nodes))


def _evaluate_node(node: ast.AST, panels: dict[str, pd.DataFrame]) -> pd.DataFrame | float:
    if isinstance(node, ast.Expression):
        return _evaluate_node(node.body, panels)
    if isinstance(node, ast.Name):
        if node.id not in panels:
            raise ValueError(f"Missing field panel: {node.id}")
        return panels[node.id]
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.UnaryOp):
        value = _evaluate_node(node.operand, panels)
        if isinstance(node.op, ast.USub):
            return -value
        if isinstance(node.op, ast.UAdd):
            return value
    if isinstance(node, ast.BinOp):
        left = _evaluate_node(node.left, panels)
        right = _evaluate_node(node.right, panels)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right.replace(0, np.nan) if isinstance(right, pd.DataFrame) else left / right
        if isinstance(node.op, ast.Pow):
            return left ** right
    if isinstance(node, ast.Call):
        args = [_evaluate_node(argument, panels) for argument in node.args]
        return OPERATORS[node.func.id](*args)
    raise ValueError(f"Unsupported node: {type(node).__name__}")


def evaluate_factor(expression: str, panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    parsed = parse_factor(expression)
    value = _evaluate_node(parsed.tree, panels)
    if not isinstance(value, pd.DataFrame):
        raise ValueError("Factor expression must produce a panel")
    return value.replace([np.inf, -np.inf], np.nan)


def factor_summary(expression: str, values: pd.DataFrame) -> dict[str, object]:
    parsed = parse_factor(expression)
    return {
        "expression": expression,
        "fields": list(parsed.fields),
        "operators": list(parsed.operators),
        "complexity": parsed.complexity,
        "coverage": float(values.notna().mean().mean()),
        "cross_sectional_std": float(values.std(axis=1).replace(0, np.nan).mean()),
    }
