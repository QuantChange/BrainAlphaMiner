from __future__ import annotations

from alpha_agent.factors.ast_features import FrequentSubtreeTracker, ast_similarity, root_genes


def test_ast_similarity_and_root_genes() -> None:
    left = "rank(delta(close, 5))"
    right = "rank(delta(close, 10))"
    assert root_genes(left)
    assert ast_similarity(left, right) > 0.5
    assert ast_similarity(left, "rank(std(volume, 20))") < 0.5


def test_frequent_subtree_tracker() -> None:
    tracker = FrequentSubtreeTracker()
    for expression in ["rank(delta(close, 5))", "rank(delta(close, 10))", "rank(delta(volume, 5))"]:
        tracker.add(expression)
    forbidden = tracker.forbidden(min_count=2)
    assert forbidden
    assert 0.0 <= tracker.novelty("rank(delta(high, 3))") <= 1.0
