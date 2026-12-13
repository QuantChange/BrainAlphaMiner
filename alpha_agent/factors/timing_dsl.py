from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

TIMING_FIELDS = {
    "market_return",
    "market_vol_20",
    "breadth_20",
    "dispersion_20",
    "relative_volume_20",
    "factor_ic_20",
    "factor_ic_change_5",
    "factor_ls_momentum_20",
    "factor_ls_vol_20",
    "factor_instability_20",
    "factor_top50_excess_return",
    "factor_top50_momentum_20",
    "factor_top50_vol_20",
    "factor_top50_hit_20",
    "term_spread",
    "credit_spread",
    "ig_spread",
    "vix",
    "rate_change_20",
    "credit_change_20",
}


@dataclass(frozen=True)
class ParsedTimingFactor:
    expression: str
    tree: ast.AST
    fields: tuple[str, ...]
    operators: tuple[str, ...]
    complexity: int


def _delta(value: pd.Series, window: int) -> pd.Series:
    return value.diff(int(window))


def _rolling(value: pd.Series, window: int, operation: str) -> pd.Series:
    rolling = value.rolling(int(window), min_periods=max(1, int(window) // 2))
    if operation == "mean":
        return rolling.mean()
    if operation == "std":
        return rolling.std()
    if operation == "zscore":
        std = rolling.std().replace(0, np.nan)
        return (value - rolling.mean()) / std
    if operation == "rank":
        return rolling.rank(pct=True) - 0.5
    raise ValueError(f"Unknown rolling operation: {operation}")


def _ema(value: pd.Series, window: int) -> pd.Series:
    return value.ewm(span=int(window), adjust=False, min_periods=1).mean()


def _log(value: pd.Series) -> pd.Series:
    return np.log(value.where(value > 0))


OPERATORS: dict[str, Callable[..., pd.Series]] = {
    "delta": _delta,
    "mean": lambda value, window: _rolling(value, window, "mean"),
    "std": lambda value, window: _rolling(value, window, "std"),
    "zscore": lambda value, window: _rolling(value, window, "zscore"),
    "rank": lambda value, window: _rolling(value, window, "rank"),
    "ema": _ema,
    "abs": lambda value: value.abs(),
    "log": _log,
    "sign": np.sign,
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


def parse_timing_expression(expression: str, max_nodes: int = 80) -> ParsedTimingFactor:
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Timing expression must be a non-empty string")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid timing syntax: {exc.msg}") from exc

    nodes = list(ast.walk(tree))
    if len(nodes) > max_nodes:
        raise ValueError(f"Timing expression is too complex: {len(nodes)} nodes")
    expected_args = {
        "delta": 2,
        "mean": 2,
        "std": 2,
        "zscore": 2,
        "rank": 2,
        "ema": 2,
        "abs": 1,
        "log": 1,
        "sign": 1,
    }
    for node in nodes:
        if type(node) not in ALLOWED_NODES:
            raise ValueError(f"Disallowed syntax: {type(node).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in OPERATORS:
                raise ValueError("Only whitelisted timing operators are allowed")
            if node.keywords or len(node.args) != expected_args[node.func.id]:
                raise ValueError(f"Invalid arguments for {node.func.id}")
        if isinstance(node, ast.Name) and node.id not in TIMING_FIELDS and node.id not in OPERATORS:
            raise ValueError(f"Unknown timing field: {node.id}")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            raise ValueError("Only numeric constants are allowed")

    fields = tuple(sorted({node.id for node in nodes if isinstance(node, ast.Name) and node.id in TIMING_FIELDS}))
    operators = tuple(sorted({node.func.id for node in nodes if isinstance(node, ast.Call)}))
    return ParsedTimingFactor(expression, tree, fields, operators, len(nodes))


def _evaluate_node(node: ast.AST, fields: dict[str, pd.Series]) -> pd.Series | float:
    if isinstance(node, ast.Expression):
        return _evaluate_node(node.body, fields)
    if isinstance(node, ast.Name):
        if node.id not in fields:
            raise ValueError(f"Missing timing field: {node.id}")
        return fields[node.id]
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.UnaryOp):
        value = _evaluate_node(node.operand, fields)
        if isinstance(node.op, ast.USub):
            return -value
        if isinstance(node.op, ast.UAdd):
            return value
    if isinstance(node, ast.BinOp):
        left = _evaluate_node(node.left, fields)
        right = _evaluate_node(node.right, fields)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right.replace(0, np.nan) if isinstance(right, pd.Series) else left / right
        if isinstance(node.op, ast.Pow):
            return left ** right
    if isinstance(node, ast.Call):
        return OPERATORS[node.func.id](*[_evaluate_node(argument, fields) for argument in node.args])
    raise ValueError(f"Unsupported node: {type(node).__name__}")


def evaluate_timing_expression(expression: str, fields: dict[str, pd.Series]) -> pd.Series:
    parsed = parse_timing_expression(expression)
    value = _evaluate_node(parsed.tree, fields)
    if not isinstance(value, pd.Series):
        raise ValueError("Timing expression must produce a time series")
    return value.replace([np.inf, -np.inf], np.nan)


def timing_summary(expression: str, values: pd.Series) -> dict[str, object]:
    parsed = parse_timing_expression(expression)
    clean = values.dropna()
    return {
        "expression": expression,
        "fields": list(parsed.fields),
        "operators": list(parsed.operators),
        "complexity": parsed.complexity,
        "coverage": float(len(clean) / len(values)) if len(values) else 0.0,
        "std": float(clean.std()) if len(clean) > 1 else 0.0,
        "autocorr_1": float(clean.autocorr(1)) if len(clean) > 2 else 0.0,
    }
