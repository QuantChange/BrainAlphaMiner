from __future__ import annotations

from alpha_agent.brain.allocator import allocate, rank_candidates
from alpha_agent.brain.feedback import feedback_summary, record_feedback


def _registry():
    alphas = []
    for index, sharpe in enumerate([1.5, 0.2, 1.1, 0.4, 1.8, 0.1]):
        alphas.append(
            {
                "id": f"A{index}",
                "family": "quality" if index % 2 else "value",
                "expression": "ts_rank(operating_income / cap, 125)" if index % 2 else "rank(close)",
                "settings": {"universe": "TOP1000", "neutralization": "SUBINDUSTRY", "decay": 4},
                "metrics": {"sharpe": sharpe},
                "status": "UNSUBMITTED",
            }
        )
    return {"alphas": alphas}


def test_allocator_ranks_and_allocates():
    candidates = [
        {"id": "C1", "family": "quality", "expression": "ts_rank(operating_income / cap, 180)"},
        {"id": "C2", "family": "new_family", "expression": "rank(close)"},
    ]
    ranked = rank_candidates(candidates, _registry(), settings={"universe": "TOP1000", "decay": 4})
    assert len(ranked) == 2
    assert ranked[0]["allocator"]["rank"] == 1
    assert ranked[0]["allocator"]["ucb_score"] >= ranked[1]["allocator"]["ucb_score"]
    assert len(allocate(candidates, _registry(), 1)) == 1


def test_feedback_records_and_bias(tmp_path):
    path = tmp_path / "feedback.jsonl"
    record_feedback("A1", "approve", "good", expression="rank(close)", path=path)
    record_feedback("A1", "reject", "bad", expression="rank(close)", path=path)
    assert feedback_summary(path)["records"] == 2
    ranked = rank_candidates(
        [{"id": "A1", "family": "value", "expression": "rank(close)"}],
        _registry(),
        feedback_path=path,
    )
    assert ranked[0]["allocator"]["features"]["feedback_bias"] < 0


def _wide_registry(count: int = 40):
    """A registry with enough spread for the ridge fit to be meaningful."""
    alphas = []
    for index in range(count):
        long_expression = index % 3 == 0
        alphas.append(
            {
                "id": f"A{index}",
                "family": f"fam{index % 5}",
                "expression": (
                    "group_neutralize(rank(-ts_rank(ts_mean(returns, 20), 250)), subindustry)"
                    if long_expression
                    else "rank(close)"
                ),
                "settings": {
                    "universe": "TOP3000",
                    "neutralization": "SUBINDUSTRY",
                    "decay": 8 if long_expression else 4,
                },
                "metrics": {"sharpe": 1.6 if long_expression else 0.3},
                "status": "UNSUBMITTED",
            }
        )
    return {"alphas": alphas}


def test_ridge_standardises_so_scale_cannot_dominate():
    # A feature in the hundreds must not outweigh a binary indicator. Before
    # standardisation the penalty shrank the indicators hard and barely touched
    # the length feature, so the fit was driven by scale rather than signal.
    import numpy as np

    from alpha_agent.brain.allocator import _fit_ridge

    signal = np.asarray([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    # Noise on a scale of hundreds, deliberately uncorrelated with the signal.
    # If the fit were scale-driven this column would swamp the indicator.
    huge = np.asarray([500.0, 480.0, 12.0, 505.0, 9.0, 470.0, 515.0, 30.0, 8.0, 490.0])
    matrix = np.column_stack([signal, huge])
    targets = np.asarray([2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0])
    model = _fit_ridge(matrix, targets)
    assert model is not None
    # The binary feature carries all the signal; the huge one is pure noise.
    assert abs(model["coefficients"][1]) > 5 * abs(model["coefficients"][2])


def test_constant_features_are_dropped():
    import numpy as np

    from alpha_agent.brain.allocator import _fit_ridge, _usable_columns

    matrix = np.column_stack(
        [np.asarray([1.0, 2.0, 3.0, 4.0, 5.0]), np.asarray([0.0, 0.0, 0.0, 0.0, 0.0])]
    )
    assert _usable_columns(matrix) == [0]
    model = _fit_ridge(matrix, np.asarray([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert model is not None
    assert model["columns"] == [0]


def test_fit_ridge_refuses_tiny_samples():
    import numpy as np

    from alpha_agent.brain.allocator import _fit_ridge

    assert _fit_ridge(np.ones((3, 2)), np.asarray([1.0, 2.0, 3.0])) is None


def test_features_are_cached_across_calls():
    from alpha_agent.brain import allocator

    allocator._FEATURE_CACHE.clear()
    candidate = {"id": "C1", "expression": "rank(close)"}
    settings = {"universe": "TOP3000", "decay": 4}
    first = allocator._features(candidate, settings)
    size_after_first = len(allocator._FEATURE_CACHE)
    second = allocator._features(candidate, settings)
    assert first == second
    assert len(allocator._FEATURE_CACHE) == size_after_first == 1


def test_ranking_prefers_the_structurally_stronger_candidate():
    # The long expression is the one the registry scores highly, so a working
    # ranker has to put it first. This is the property that was broken before
    # standardisation.
    candidates = [
        {"id": "weak", "family": "fam1", "expression": "rank(close)"},
        {
            "id": "strong",
            "family": "fam1",
            "expression": "group_neutralize(rank(-ts_rank(ts_mean(returns, 20), 250)), subindustry)",
        },
    ]
    ranked = rank_candidates(candidates, _wide_registry(), settings={"universe": "TOP3000", "decay": 8})
    assert ranked[0]["id"] == "strong"


def test_allocator_summary_reports_dropped_features():
    from alpha_agent.brain.allocator import allocator_summary

    summary = allocator_summary(_wide_registry())
    assert summary["training_rows"] == 40
    assert summary["usable_feature_count"] <= summary["feature_count"]
    # literature_score is never populated in the real registry, so it must be
    # reported as dropped rather than silently consuming a degree of freedom.
    assert "literature_score" in summary["dropped_constant_features"]


def test_walk_forward_evaluation_reports_lift():
    from alpha_agent.brain.allocator_eval import evaluate

    registry = {"alphas": []}
    for index in range(60):
        strong = index % 2 == 0
        registry["alphas"].append(
            {
                "id": f"A{index}",
                "date_created": f"2026-01-{(index % 28) + 1:02d}",
                "family": f"fam{index % 3}",
                "expression": "group_neutralize(rank(ts_rank(returns, 250)), subindustry)"
                if strong
                else "rank(close)",
                "settings": {"universe": "TOP3000", "decay": 8},
                "metrics": {"sharpe": 1.7 if strong else 0.2},
                "status": "UNSUBMITTED",
            }
        )
    report = evaluate(registry, lambda candidates, train: rank_candidates(candidates, train), folds=3)
    assert "error" not in report
    assert report["lift"] > 0
    assert report["top_mean_sharpe"] > report["baseline_mean_sharpe"]
