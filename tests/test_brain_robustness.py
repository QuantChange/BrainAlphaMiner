from __future__ import annotations

from alpha_agent.brain.robustness import (
    build_brain_jobs,
    evaluate_brain_robustness,
    generate_brain_variants,
)


def test_generate_brain_variants_does_not_touch_field_digits():
    expression = "ts_rank(operating_income / cap, 125) + rank(implied_volatility_call_120 - implied_volatility_put_120)"
    variants = generate_brain_variants(expression, max_variants=20)
    assert variants
    assert "125" in expression
    assert "call_120" in expression
    for variant in variants:
        assert "call_120" in variant["expression"]
        assert "put_120" in variant["expression"]
        assert "call_100" not in variant["expression"]


def test_build_brain_jobs_includes_base_variants_and_oos():
    jobs = build_brain_jobs(
        {"family": "test", "expression": "ts_rank(close, 20)"},
        {"universe": "TOP1000"},
        {"universe": "TOP1000", "testPeriod": "P1Y"},
        max_variants=4,
    )
    kinds = [job["kind"] for job in jobs]
    assert kinds.count("base") == 1
    assert kinds.count("oos") == 1
    assert kinds.count("variant") >= 3


def _result(sharpe: float, fitness: float, checks: list[str] | None = None):
    return {
        "metrics": {"sharpe": sharpe, "fitness": fitness, "turnover": 0.2},
        "checks": [{"name": f"check_{i}", "result": result} for i, result in enumerate(checks or ["PASS"])],
    }


def test_brain_robustness_pass_and_fail():
    base = _result(1.5, 1.2)
    variants = [_result(1.1, 1.1), _result(0.8, 1.0), _result(1.4, 1.3)]
    oos = _result(0.9, 1.05)
    report = evaluate_brain_robustness(base, variants, oos=oos)
    assert report["passed"] is True
    assert report["n_variants"] == 3

    failed = evaluate_brain_robustness(base, variants, oos=_result(-0.1, 1.0))
    assert failed["passed"] is False
    assert "OOS Sharpe non-positive" in failed["reasons"]
