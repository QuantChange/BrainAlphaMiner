from __future__ import annotations

import pytest

from alpha_agent.brain.mutation import (
    FAMILY_ORDER,
    RELATIONS,
    TRANSFORMS,
    generate_mechanism_mutations,
    relation_catalog,
)
from alpha_agent.brain.operators import (
    ACCESSIBLE_OPERATORS,
    KNOWN_OPERATORS,
    RESTRICTED_OPERATORS,
    TS_REGRESSION_RETTYPES,
)
from alpha_agent.brain.verifier import CALL_RE

RESTRICTED_RELATIONS = {"cs_residual", "cs_orthogonal", "hold", "clamp"}
RESTRICTED_TRANSFORMS = {"decay_exp", "returns", "skew", "kurt"}


def test_mechanism_mutations_are_structured_and_unique():
    candidates = generate_mechanism_mutations(max_candidates=12)
    assert len(candidates) == 12
    expressions = [candidate["expression"] for candidate in candidates]
    assert len(set(expressions)) == len(expressions)
    assert all(candidate["mutation"]["relation"] in RELATIONS for candidate in candidates)
    assert all("hypothesis" in candidate and "rationale" in candidate for candidate in candidates)
    assert any("ts_rank" in expression for expression in expressions)


def test_generation_is_deterministic():
    first = generate_mechanism_mutations(max_candidates=40)
    second = generate_mechanism_mutations(max_candidates=40)
    assert [item["expression"] for item in first] == [item["expression"] for item in second]


def test_every_relation_family_survives_a_small_budget():
    candidates = generate_mechanism_mutations(max_candidates=len(FAMILY_ORDER) * 2)
    families = {candidate["mutation"]["relation_family"] for candidate in candidates}
    assert families == set(FAMILY_ORDER)


def test_previously_dead_relations_are_now_reachable():
    candidates = generate_mechanism_mutations(max_candidates=400)
    relations = {candidate["mutation"]["relation"] for candidate in candidates}
    # trade_when and the level transform were unreachable before the fix.
    assert "gate" in relations
    assert any(candidate["mutation"]["left_transform"] == "level" for candidate in candidates)
    assert any(candidate["mutation"]["right_transform"] == "level" for candidate in candidates)


def test_order_sensitive_relations_see_both_directions():
    candidates = generate_mechanism_mutations(max_candidates=400)
    spreads = [
        (candidate["mutation"]["left_source"], candidate["mutation"]["right_source"])
        for candidate in candidates
        if candidate["mutation"]["relation"] == "spread"
    ]
    reversed_pairs = {(right, left) for left, right in spreads}
    assert any(pair in reversed_pairs for pair in spreads)


def test_expanded_transforms_include_weighted_averages():
    assert "decay" in TRANSFORMS
    candidates = generate_mechanism_mutations(max_candidates=400)
    assert any("ts_decay_linear(" in candidate["expression"] for candidate in candidates)


def test_restricted_operators_are_excluded_by_default():
    candidates = generate_mechanism_mutations(max_candidates=400)
    used = set()
    for candidate in candidates:
        used.update(CALL_RE.findall(candidate["expression"]))
    assert used <= ACCESSIBLE_OPERATORS
    assert not (used & RESTRICTED_OPERATORS)
    transforms = {candidate["mutation"]["left_transform"] for candidate in candidates}
    transforms |= {candidate["mutation"]["right_transform"] for candidate in candidates}
    assert not (transforms & RESTRICTED_TRANSFORMS)


def test_restricted_relations_are_excluded_by_default():
    candidates = generate_mechanism_mutations(max_candidates=400)
    relations = {candidate["mutation"]["relation"] for candidate in candidates}
    assert not (relations & RESTRICTED_RELATIONS)


def test_include_restricted_reaches_the_locked_structures():
    candidates = generate_mechanism_mutations(max_candidates=400, include_restricted=True)
    relations = {candidate["mutation"]["relation"] for candidate in candidates}
    assert RESTRICTED_RELATIONS <= relations


def test_hump_uses_the_keyword_threshold():
    candidates = generate_mechanism_mutations(max_candidates=400)
    hump = [c["expression"] for c in candidates if c["mutation"]["relation"] == "hump"]
    assert hump
    # hump takes one positional argument; a bare second argument is an arity error.
    assert all("hump=0.01" in expression for expression in hump)
    assert not any(expression.endswith(", 0.01)") for expression in hump)


def test_orthogonalization_relations_use_regression_operators():
    candidates = generate_mechanism_mutations(max_candidates=400)
    by_relation = {candidate["mutation"]["relation"]: candidate["expression"] for candidate in candidates}
    assert "ts_regression(" in by_relation["ts_residual"]
    assert "rettype=0" in by_relation["ts_residual"]
    assert "rettype=3" in by_relation["ts_fitted"]
    restricted = generate_mechanism_mutations(max_candidates=400, include_restricted=True)
    restricted_by_relation = {c["mutation"]["relation"]: c["expression"] for c in restricted}
    assert "regression_neut(" in restricted_by_relation["cs_residual"]
    assert "vector_neut(" in restricted_by_relation["cs_orthogonal"]


def test_condition_relations_cover_both_if_else_and_trade_when():
    candidates = generate_mechanism_mutations(max_candidates=400)
    by_relation = {candidate["mutation"]["relation"]: candidate["expression"] for candidate in candidates}
    assert by_relation["switch_amp"].startswith("if_else(")
    assert by_relation["switch_sign"].startswith("if_else(")
    assert by_relation["gate"].startswith("trade_when(")


def test_relation_and_transform_selection_narrows_the_space():
    candidates = generate_mechanism_mutations(
        max_candidates=20,
        relations=["agreement"],
        transforms=["level", "trend"],
    )
    assert candidates
    assert all(candidate["mutation"]["relation"] == "agreement" for candidate in candidates)
    assert all(
        candidate["mutation"]["left_transform"] in {"level", "trend"}
        and candidate["mutation"]["right_transform"] in {"level", "trend"}
        for candidate in candidates
    )


def test_unknown_relation_or_transform_is_rejected():
    with pytest.raises(KeyError):
        generate_mechanism_mutations(max_candidates=5, relations=["not_a_relation"])
    with pytest.raises(KeyError):
        generate_mechanism_mutations(max_candidates=5, transforms=["not_a_transform"])


def test_relation_catalog_reports_the_space():
    catalog = relation_catalog()
    assert catalog["relations"]["ts_residual"]["family"] == "orthogonalize"
    assert set(catalog["families"]) == set(FAMILY_ORDER)
    assert "cs_residual" not in catalog["relations"]
    assert catalog["restricted_operators"] == sorted(RESTRICTED_OPERATORS)
    full = relation_catalog(include_restricted=True)
    assert "cs_residual" in full["relations"]
    assert len(full["transforms"]) == len(TRANSFORMS)


def test_every_generated_operator_exists_and_is_callable():
    candidates = generate_mechanism_mutations(max_candidates=200)
    used = set()
    for candidate in candidates:
        used.update(CALL_RE.findall(candidate["expression"]))
    assert used <= KNOWN_OPERATORS
    assert used <= ACCESSIBLE_OPERATORS


def test_regression_rettype_table_matches_platform():
    assert TS_REGRESSION_RETTYPES[0].startswith("error term")
    assert TS_REGRESSION_RETTYPES[2].startswith("slope")
    assert TS_REGRESSION_RETTYPES[6].startswith("r-square")
    assert max(TS_REGRESSION_RETTYPES) == 9
