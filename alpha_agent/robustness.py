from __future__ import annotations

import ast
import itertools
from dataclasses import dataclass

import pandas as pd

from alpha_agent.agents.factor_agent import evaluate_candidates


@dataclass(frozen=True)
class Hyperparameter:
    const_index: int
    value: float | int


def _constant_nodes(tree: ast.AST) -> list[ast.Constant]:
    return [node for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, (int, float))]


def extract_hyperparameters(expression: str) -> list[Hyperparameter]:
    tree = ast.parse(expression, mode="eval")
    parameters = []
    for index, node in enumerate(_constant_nodes(tree)):
        value = node.value
        if abs(float(value)) < 1e-3:
            continue
        parameters.append(Hyperparameter(index, value))
    return parameters


def _replace_constant(expression: str, const_index: int, value: float | int) -> str:
    tree = ast.parse(expression, mode="eval")
    nodes = _constant_nodes(tree)
    nodes[const_index].value = value
    return ast.unparse(tree)


def _parameter_values(parameter: Hyperparameter, factor: float) -> float | int:
    if isinstance(parameter.value, int):
        return max(1, int(round(parameter.value * factor)))
    return float(parameter.value * factor)


def generate_hyperparameter_variants(expression: str, max_variants: int = 20) -> list[dict[str, object]]:
    parameters = extract_hyperparameters(expression)
    if not parameters:
        return []
    grids = []
    for parameter in parameters:
        values = {parameter.value}
        for factor in (0.6, 0.8, 1.2, 1.4):
            values.add(_parameter_values(parameter, factor))
        grids.append(sorted(values))
    variants: list[dict[str, object]] = []
    for combination in itertools.product(*grids):
        if all(value == parameter.value for value, parameter in zip(combination, parameters)):
            continue
        variant = expression
        changes = {}
        for parameter, value in zip(parameters, combination):
            if value == parameter.value:
                continue
            variant = _replace_constant(variant, parameter.const_index, value)
            changes[str(parameter.value)] = value
        variants.append({"expression": variant, "changes": changes})
        if len(variants) >= max_variants:
            break
    return variants


def _records(frame: pd.DataFrame, prefix: str) -> list[dict[str, object]]:
    records = []
    for row in frame.to_dict("records"):
        records.append(
            {
                "expression": row.get("expression"),
                "status": row.get("status"),
                "reason": row.get("reason", ""),
                f"{prefix}_ic": row.get("valid_ic", 0.0),
                f"{prefix}_rank_ic": row.get("valid_rank_ic", 0.0),
                f"{prefix}_icir": row.get("valid_icir", 0.0),
                f"{prefix}_top50_sharpe": row.get("valid_top50_excess_sharpe", 0.0),
                f"{prefix}_top50_ann": row.get("valid_top50_excess_ann", 0.0),
                "coverage": row.get("coverage", 0.0),
            }
        )
    return records


def evaluate_robustness(
    candidate: dict[str, str],
    panels: dict[str, pd.DataFrame],
    train_end: str,
    valid_start: str,
    valid_end: str,
    oos_start: str,
    oos_end: str,
    max_variants: int = 20,
    min_positive_ratio: float = 0.7,
) -> dict[str, object]:
    variants = generate_hyperparameter_variants(candidate["expression"], max_variants=max_variants)
    candidates = [candidate] + [
        {**candidate, "expression": variant["expression"], "family": f"{candidate.get('family', '')}_variant"}
        for variant in variants
    ]
    validation = evaluate_candidates(candidates, panels, train_end, valid_start, valid_end)
    oos = evaluate_candidates(candidates, panels, valid_end, oos_start, oos_end)
    validation_records = _records(validation, "valid")
    oos_records = _records(oos, "oos")
    for record, oos_record, variant in zip(validation_records, oos_records, [None] + variants):
        record.update({key: value for key, value in oos_record.items() if key.startswith("oos_")})
        record["changes"] = variant["changes"] if variant else {}

    base_validation = validation_records[0]
    base_oos = oos_records[0]
    variant_validation = validation_records[1:]
    variant_oos = oos_records[1:]
    positive_ic_ratio = (
        sum(float(record["valid_ic"]) > 0 for record in variant_validation) / len(variant_validation)
        if variant_validation
        else 0.0
    )
    positive_sharpe_ratio = (
        sum(float(record["valid_top50_sharpe"]) > 0 for record in variant_validation) / len(variant_validation)
        if variant_validation
        else 0.0
    )
    positive_oos_ratio = (
        sum(float(record["oos_top50_sharpe"]) > 0 for record in variant_oos) / len(variant_oos)
        if variant_oos
        else 0.0
    )
    reasons = []
    if len(variants) < 3:
        reasons.append("fewer than 3 hyperparameter variants")
    if positive_ic_ratio < min_positive_ratio:
        reasons.append(f"validation IC positive ratio {positive_ic_ratio:.2f} < {min_positive_ratio:.2f}")
    if positive_sharpe_ratio < min_positive_ratio:
        reasons.append(f"validation Top-50 Sharpe positive ratio {positive_sharpe_ratio:.2f} < {min_positive_ratio:.2f}")
    if float(base_oos["oos_ic"]) <= 0 or float(base_oos["oos_rank_ic"]) <= 0:
        reasons.append("OOS IC/RankIC non-positive")
    if float(base_oos["oos_top50_sharpe"]) <= 0:
        reasons.append("OOS Top-50 Sharpe non-positive")
    if positive_oos_ratio < min_positive_ratio:
        reasons.append(f"OOS variant positive ratio {positive_oos_ratio:.2f} < {min_positive_ratio:.2f}")

    return {
        "candidate": candidate,
        "passed": not reasons,
        "reasons": reasons,
        "n_variants": len(variants),
        "positive_ic_ratio": positive_ic_ratio,
        "positive_top50_sharpe_ratio": positive_sharpe_ratio,
        "positive_oos_ratio": positive_oos_ratio,
        "base_validation": base_validation,
        "base_oos": base_oos,
        "variants": validation_records,
    }
