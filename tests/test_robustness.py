from __future__ import annotations

from alpha_agent.robustness import extract_hyperparameters, generate_hyperparameter_variants


def test_extract_and_generate_variants() -> None:
    expression = "rank(delta(close, 5))"
    parameters = extract_hyperparameters(expression)
    assert len(parameters) == 1
    variants = generate_hyperparameter_variants(expression)
    assert len(variants) >= 3
    assert all(variant["expression"] != expression for variant in variants)


def test_epsilon_is_ignored() -> None:
    expression = "rank((close - min(low, 10)) / (max(high, 10) - min(low, 10) + 0.0001))"
    parameters = extract_hyperparameters(expression)
    assert all(abs(float(parameter.value)) >= 1e-3 for parameter in parameters)
    variants = generate_hyperparameter_variants(expression, max_variants=10)
    assert len(variants) >= 3
