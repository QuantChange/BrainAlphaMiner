from __future__ import annotations

from alpha_agent.brain.structure import analyze_structure, structural_signature
from alpha_agent.brain.success_memory import (
    DISTILLED_RULES,
    build_success_memory,
    save_success_memory,
    success_feedback,
)


def test_structure_separates_grouping_choices():
    subindustry = analyze_structure(
        "iv = implied_volatility_call_120 - implied_volatility_put_120; "
        "opt = if_else(is_nan(rank(group_neutralize(iv,subindustry))),0,"
        "rank(group_neutralize(iv,subindustry))); "
        "roe = rank(ts_rank(return_equity, 250)); "
        "group_neutralize(opt + roe, subindustry)"
    )
    assert subindustry["known_groupings"] == ["subindustry"]
    assert subindustry["nan_fill"] is True
    assert subindustry["multi_statement"] is True
    assert "trend" in subindustry["transform_classes"]

    buckets = analyze_structure(
        "iv_diff = implied_volatility_call_120 - implied_volatility_put_120; "
        'vol_group = bucket(rank(historical_volatility_120),range="0.1,1,0.1"); '
        "opt = rank(group_neutralize(iv_diff,vol_group)); "
        "group_neutralize(opt, vol_group)"
    )
    assert "vol_group" in buckets["known_groupings"]
    assert buckets["has_bucket"] is True
    assert buckets["nan_fill"] is False
    # The two must not collapse into one signature, since grouping is what
    # actually moved self-correlation.
    assert structural_signature(subindustry) != structural_signature(buckets)


def test_structure_ignores_local_variables():
    analysis = analyze_structure("x = close; rank(x) + volume")
    assert "x" not in analysis["fields"]
    assert "close" in analysis["fields"]
    assert "volume" in analysis["fields"]
    assert analysis["multi_statement"] is True


def test_structure_flags_restricted_and_unknown_operators():
    restricted = analyze_structure("rank(regression_neut(rank(close), rank(volume)))")
    assert restricted["restricted_operators"] == ["regression_neut"]
    unknown = analyze_structure("rank(ts_cov(close, volume, 20))")
    assert unknown["unknown_operators"] == ["ts_cov"]


def test_signature_is_stable_across_window_changes():
    base = "2 * rank(ts_rank(operating_income / cap, 150)) + rank(ts_rank(return_equity, 250))"
    variant = "2 * rank(ts_rank(operating_income / cap, 125)) + rank(ts_rank(return_equity, 60))"
    assert structural_signature(analyze_structure(base)) == structural_signature(
        analyze_structure(variant)
    )


def _alpha(alpha_id, expression, **overrides):
    alpha = {
        "id": alpha_id,
        "expression": expression,
        "status": "UNSUBMITTED",
        "metrics": {"sharpe": 1.5, "fitness": 1.1},
        "checks": [
            {"name": "LOW_SHARPE", "result": "PASS", "value": 1.5, "limit": 1.25},
            {"name": "SELF_CORRELATION", "result": "PENDING", "value": None, "limit": 0.7},
        ],
    }
    alpha.update(overrides)
    return alpha


def test_success_memory_reports_feature_and_signature_stats():
    # MIN_FEATURE_SUPPORT is 5, so a feature needs at least that many alphas
    # before its statistics are reported.
    registry = {
        "alphas": [
            _alpha("A1", "rank(group_neutralize(close, subindustry))"),
            _alpha("A2", "rank(group_neutralize(volume, subindustry))"),
            _alpha("A3", "rank(group_neutralize(close, subindustry))", metrics={"sharpe": 0.4},
                   checks=[{"name": "LOW_SHARPE", "result": "FAIL", "value": 0.4, "limit": 1.25}]),
            _alpha("A4", "rank(group_neutralize(open, subindustry))"),
            _alpha("A5", "rank(group_neutralize(high, subindustry))"),
            _alpha("A6", "rank(close)"),
        ]
    }
    memory = build_success_memory(registry)
    assert memory["n_alphas"] == 6
    assert "grouping=subindustry" in memory["feature_stats"]
    stats = memory["feature_stats"]["grouping=subindustry"]
    assert stats["n"] == 5
    assert stats["pass_rate"] == 4 / 5
    assert stats["mean_sharpe"] is not None
    # A feature below the support threshold stays out, so small samples cannot
    # masquerade as evidence.
    assert "grouping=none" not in memory["feature_stats"]


def test_saturation_flags_a_signature_occupied_by_a_submitted_alpha():
    registry = {
        "alphas": [
            _alpha("A1", "rank(group_neutralize(close, subindustry))", status="ACTIVE"),
            _alpha("A2", "rank(group_neutralize(volume, subindustry))"),
        ]
    }
    memory = build_success_memory(registry)
    assert memory["saturated_signatures"]
    reasons = [
        reason
        for signature in memory["saturated_signatures"]
        for reason in memory["signature_stats"][signature]["saturation_reasons"]
    ]
    assert any("submitted alpha" in reason for reason in reasons)


def test_prompt_text_mentions_saturation_and_rules():
    registry = {
        "alphas": [
            _alpha("A1", "rank(group_neutralize(close, subindustry))", status="ACTIVE"),
            _alpha("A2", "rank(group_neutralize(volume, subindustry))"),
        ]
    }
    text = success_feedback(build_success_memory(registry))
    assert "Success memory" in text
    assert "saturated" in text.lower()
    for rule in DISTILLED_RULES:
        assert rule["id"] in text


def test_distilled_rules_carry_evidence():
    for rule in DISTILLED_RULES:
        assert rule["statement"]
        assert rule["evidence"]
        assert rule["applies_to"]


def test_save_round_trips(tmp_path):
    registry = {"alphas": [_alpha("A1", "rank(close)")]}
    memory = build_success_memory(registry)
    path = save_success_memory(memory, path=tmp_path / "success.json")
    assert path.exists()
    assert "feature_stats" in path.read_text(encoding="utf-8")
