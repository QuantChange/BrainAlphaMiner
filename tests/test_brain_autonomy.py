from __future__ import annotations

import json
from pathlib import Path

import pytest

from alpha_agent.brain import feasibility
from alpha_agent.brain.correlate import gate, mutual, pearson
from alpha_agent.brain.family_ledger import KILLED, PROMOTED, FamilyLedger, FieldState
from alpha_agent.brain.planner import (
    PROBE,
    plan_from_observation,
    signal_fields,
)
from alpha_agent.brain.repair import Candidate, measurement_fix, repair_plan


def observation(sharpe, returns, turnover, failing=(), sub=None, sub_limit=None):
    return feasibility.Observation(
        sharpe=sharpe,
        returns=returns,
        turnover=turnover,
        failing=tuple(failing),
        sub_universe=sub,
        sub_universe_limit=sub_limit,
    )


# --- fitness arithmetic ---------------------------------------------------


@pytest.mark.parametrize(
    "sharpe,returns,turnover,expected",
    [
        (1.95, 0.1822, 0.6284, 1.05),
        (2.13, 0.1722, 0.5906, 1.15),
        (1.40, 0.0646, 0.1085, 1.01),
        (1.27, 0.0767, 0.1968, 0.79),
        (1.86, 0.1132, 0.6077, 0.80),
    ],
)
def test_fitness_reproduces_platform_values(sharpe, returns, turnover, expected):
    # Values read off real alphas, so a drift in the formula shows up here.
    assert feasibility.fitness(sharpe, returns, turnover) == pytest.approx(expected, abs=0.01)


def test_fitness_uses_the_turnover_floor():
    # Below 0.125 the platform stops penalising turnover, so two alphas with
    # different turnovers must score identically.
    assert feasibility.fitness(1.4, 0.065, 0.04) == feasibility.fitness(1.4, 0.065, 0.12)


def test_required_sharpe_falls_as_returns_rise():
    assert feasibility.required_sharpe(0.17, 0.125) < feasibility.required_sharpe(0.05, 0.125)


# --- the static gate ------------------------------------------------------


def test_low_sharpe_is_killed_without_a_repair():
    verdict = feasibility.judge(observation(0.46, 0.0129, 0.1002, ["LOW_SHARPE", "LOW_FITNESS"]))
    assert verdict.status == feasibility.KILL
    assert "below" in verdict.reason


def test_sharpe_near_miss_is_repairable():
    # 1.24 against a 1.25 gate: the window lever took this family to 1.40.
    verdict = feasibility.judge(observation(1.24, 0.05, 0.1167, ["LOW_SHARPE", "LOW_FITNESS"]))
    assert verdict.status == feasibility.REPAIR
    assert feasibility.SHARPE_NEAR_MISS in verdict.blocking


def test_sub_universe_failure_is_not_repairable():
    # Settings cannot rescue it; only a different overlay can, which is a
    # different mechanism rather than a repair.
    verdict = feasibility.judge(
        observation(1.6, 0.15, 0.3, ["LOW_SUB_UNIVERSE_SHARPE"])
    )
    assert verdict.status == feasibility.KILL
    assert "overlay" in verdict.reason


def test_unreachable_fitness_is_killed():
    # Returns this low would need a Sharpe no lever reaches.
    verdict = feasibility.judge(observation(1.3, 0.01, 0.4, ["LOW_FITNESS"]))
    assert verdict.status == feasibility.KILL


def test_clean_alpha_passes():
    verdict = feasibility.judge(observation(1.40, 0.0646, 0.1085))
    assert verdict.status == feasibility.PASS


# --- the second stage: did the repair move anything? -----------------------


def test_repair_that_collapses_returns_is_worsening():
    before = observation(1.27, 0.0767, 0.1968)
    after = observation(0.91, 0.0490, 0.1069)
    status, _ = feasibility.repair_progress(before, after)
    assert status == feasibility.WORSENING


def test_repair_that_keeps_the_signal_is_improving():
    before = observation(1.26, 0.0491, 0.0943)
    after = observation(1.37, 0.0657, 0.0877)
    status, _ = feasibility.repair_progress(before, after)
    assert status == feasibility.IMPROVING


def test_repair_that_changes_nothing_is_stalled():
    before = observation(1.37, 0.0657, 0.0877)
    after = observation(1.40, 0.0646, 0.1085)
    status, _ = feasibility.repair_progress(before, after)
    assert status == feasibility.STALLED


# --- the canonical shape --------------------------------------------------


@pytest.mark.parametrize(
    "expression",
    [
        "group_neutralize(rank(-ts_rank(returns, 250)), subindustry)",
        "group_neutralize(rank(-ts_rank(if_else(is_nan(news_max_up_ret), 0, news_max_up_ret), 250)), subindustry)",
        "group_neutralize(rank(-ts_rank(ts_mean(if_else(is_nan(news_max_up_ret), 0, news_max_up_ret), 20), 500)), subindustry)",
        "group_neutralize(rank(ts_rank(volume, 120)), sector)",
    ],
)
def test_candidate_round_trips(expression):
    recovered = Candidate.parse(expression)
    assert recovered is not None
    assert recovered.expression == expression


def test_parse_returns_none_for_a_shape_it_does_not_own():
    assert Candidate.parse("rank(ts_rank(close, 20)) - rank(volume)") is None


def test_measurement_fix_only_fires_on_measurement_failures():
    raw = Candidate(signal="news_max_up_ret")
    assert measurement_fix(raw, ("LOW_FITNESS",)) is None
    assert measurement_fix(raw, ("HIGH_TURNOVER",)) is not None
    assert measurement_fix(raw, ("CONCENTRATED_WEIGHT",)) is not None
    # Already filled, so there is nothing left to fix.
    filled = Candidate(signal="news_max_up_ret", nan_filled=True)
    assert measurement_fix(filled, ("CONCENTRATED_WEIGHT",)) is None


def test_repair_plan_respects_payoff_order():
    plan = repair_plan(
        Candidate(signal="x", nan_filled=True),
        ("LOW_FITNESS",),
    )
    # widen_window offers the next step and its midpoint, so it appears twice.
    assert [lever.name for lever, _ in plan] == [
        "widen_window",
        "widen_window",
        "smooth",
        "raise_decay",
    ]
    windows = [next_candidate.window for lever, next_candidate in plan if lever.name == "widen_window"]
    assert windows == [500, 375]


def test_near_miss_restricts_the_plan_to_the_window():
    # Smoothing or filling a near miss pushes it further from the gate.
    plan = repair_plan(Candidate(signal="x"), (feasibility.SHARPE_NEAR_MISS, "LOW_FITNESS"))
    assert {lever.name for lever, _ in plan} == {"widen_window"}


def test_widen_window_offers_a_midpoint_between_coarse_steps():
    # At decay 16 on the news family, 250 passed sub-universe but missed
    # fitness while 500 cleared fitness and missed sub-universe by 0.03, so the
    # feasible point can sit between two steps.
    plan = repair_plan(
        Candidate(signal="x", window=250, decay=16),
        ("LOW_FITNESS", "LOW_SUB_UNIVERSE_SHARPE"),
    )
    windows = sorted(
        next_candidate.window
        for lever, next_candidate in plan
        if lever.name == "widen_window"
    )
    assert windows == [375, 500]


def test_repair_plan_skips_shapes_already_tried():
    candidate = Candidate(signal="x", nan_filled=True)
    plan = repair_plan(candidate, ("LOW_FITNESS",), tried={Candidate(signal="x", nan_filled=True, window=500).label()})
    labels = [next_candidate.label() for _, next_candidate in plan]
    assert "w500_d8_nanfill_neg" not in labels


# --- correlation gate -----------------------------------------------------


def test_pearson_recovers_known_correlations():
    left = {f"2020-01-{day:02d}": float(day) for day in range(1, 31)}
    assert pearson(left, left) == pytest.approx(1.0)
    mirrored = {date: -value for date, value in left.items()}
    assert pearson(left, mirrored) == pytest.approx(-1.0)


def test_pearson_needs_enough_overlap():
    assert pearson({"a": 1.0}, {"a": 2.0}) is None


def test_gate_rejects_a_candidate_already_in_the_pool():
    series = {
        "candidate": {f"d{i}": float(i) for i in range(60)},
        "shipped": {f"d{i}": float(i) * 1.01 + 0.5 for i in range(60)},
    }
    verdict = gate("candidate", series, ["shipped"])
    assert verdict["result"] == "FAIL"


def test_mutual_groups_correlated_candidates():
    base = {f"d{i}": float(i) for i in range(60)}
    series = {
        "a": base,
        "b": {date: value * 1.02 for date, value in base.items()},
        "c": {f"d{i}": float((i * 7) % 13) for i in range(60)},
    }
    result = mutual(["a", "b", "c"], series)
    assert result["independent_count"] == 2


# --- family ledger --------------------------------------------------------


def test_ledger_round_trips_through_disk(tmp_path: Path):
    ledger = FamilyLedger()
    ledger.record_trial("f1", "A1", "w250_d8_neg", 1.2, 0.8, category="News")
    ledger.kill("f2", "Sharpe too low", category="Model")
    ledger.promote("f3", "A3", "clears everything", category="News")
    path = tmp_path / "family_ledger.json"
    ledger.save(path)

    reloaded = FamilyLedger.load(path)
    assert reloaded.get("f1").status == "probed"
    assert reloaded.get("f2").status == KILLED
    assert reloaded.get("f3").status == PROMOTED
    assert reloaded.tried("f1") == {"w250_d8_neg"}


def test_ledger_keeps_the_best_sharpe_seen():
    ledger = FamilyLedger()
    ledger.record_trial("f", "A1", "one", 1.0, 0.5)
    ledger.record_trial("f", "A2", "two", 1.8, 0.9)
    ledger.record_trial("f", "A3", "three", 0.4, 0.2)
    assert ledger.get("f").best_sharpe == pytest.approx(1.8)


def test_empty_ledger_loads_from_a_missing_file(tmp_path: Path):
    assert FamilyLedger.load(tmp_path / "nope.json").fields == {}


# --- planner --------------------------------------------------------------


def test_signal_fields_excludes_grouping_arguments():
    catalog = {
        "fields": [
            {"id": "returns", "semantic_tags": ["price"]},
            {"id": "subindustry", "semantic_tags": ["other"]},
        ]
    }
    fields = signal_fields(
        "group_neutralize(rank(-ts_rank(returns, 250)), subindustry)", catalog
    )
    assert fields == ["returns"]


def test_measurement_failure_is_measured_before_it_is_judged():
    ledger = FamilyLedger()
    actions = plan_from_observation(
        "news_max_up_ret",
        "A1",
        Candidate(signal="news_max_up_ret"),
        observation(0.97, 0.02, 1.2068, ["LOW_SHARPE", "LOW_FITNESS", "HIGH_TURNOVER"]),
        ledger,
    )
    assert [action.kind for action in actions] == ["measure"]
    assert actions[0].candidate.nan_filled is True


def test_infeasible_family_is_killed_after_the_measurement_fix():
    # The real idiovol path: the raw probe is not judgeable, and the fill then
    # shows the family has no room. Four simulations instead of forty-eight.
    ledger = FamilyLedger()
    raw = observation(1.27, 0.0767, 0.1968, ["LOW_FITNESS", "CONCENTRATED_WEIGHT"])
    first = plan_from_observation(
        "unsystematic_risk_last_360_days",
        "A1",
        Candidate(signal="unsystematic_risk_last_360_days"),
        raw,
        ledger,
    )
    assert first[0].kind == "measure"

    filled = observation(0.91, 0.0490, 0.1069, ["LOW_SHARPE", "LOW_FITNESS"])
    second = plan_from_observation(
        "unsystematic_risk_last_360_days",
        "A2",
        first[0].candidate,
        filled,
        ledger,
    )
    assert [action.kind for action in second] == ["kill"]


def test_repair_actions_start_from_the_shape_that_was_simulated():
    ledger = FamilyLedger()
    winner_shape = Candidate.parse(
        "group_neutralize(rank(-ts_rank(ts_mean(if_else(is_nan(news_max_up_ret), 0, "
        "news_max_up_ret), 20), 500)), subindustry)"
    )
    actions = plan_from_observation(
        "news_max_up_ret",
        "A1",
        winner_shape,
        observation(1.37, 0.0657, 0.0877, ["LOW_FITNESS"]),
        ledger,
    )
    for action in actions:
        assert action.candidate is not None
        assert action.candidate.smooth == 20
        assert action.candidate.nan_filled is True
        assert action.candidate.window >= 500


def test_probe_covers_both_signs():
    from alpha_agent.brain.repair import probe

    candidates = probe("some_field")
    assert {candidate.sign for candidate in candidates} == {-1, 1}
    assert all(candidate.window == 250 for candidate in candidates)


# --- shape proposals ------------------------------------------------------


class _FakeUsage:
    input_tokens = 100
    output_tokens = 200


class _FakeClient:
    def __init__(self, payload):
        self.payload = payload

    def chat(self, messages, **kwargs):
        return json.dumps(self.payload), _FakeUsage()


def _catalog():
    return {
        "fields": [
            {"id": "close", "usable_matrix": True, "coverage": 1.0, "semantic_tags": ["price"]},
            {"id": "volume", "usable_matrix": True, "coverage": 1.0, "semantic_tags": ["price"]},
            {"id": "subindustry", "usable_matrix": False, "coverage": 1.0, "semantic_tags": ["other"]},
        ]
    }


def test_shape_signature_drops_the_field_tag_segment():
    from alpha_agent.brain.shapes import shape_signature_of

    assert shape_signature_of("group=subindustry|nanfill=0|multi=0|xf=trend|tags=price") == (
        "group=subindustry|nanfill=0|multi=0|xf=trend"
    )


def test_canonical_shape_is_rejected():
    from alpha_agent.brain.shapes import CANONICAL_SHAPE, validate_shape

    proposal = validate_shape(CANONICAL_SHAPE, _catalog(), set(), set())
    assert proposal.rejected
    assert "canonical" in proposal.rejected


def test_shape_without_a_placeholder_is_rejected():
    from alpha_agent.brain.shapes import validate_shape

    proposal = validate_shape("group_neutralize(rank(close), subindustry)", _catalog(), set(), set())
    assert "no {signal}" in proposal.rejected


def test_unknown_placeholder_is_rejected():
    from alpha_agent.brain.shapes import validate_shape

    proposal = validate_shape("rank({signal}) - {other}", _catalog(), set(), set())
    assert "unknown placeholder" in proposal.rejected


def test_restricted_operator_is_rejected():
    from alpha_agent.brain.shapes import validate_shape

    proposal = validate_shape(
        "rank(-ts_rank(regression_neut({signal}, volume), 60))", _catalog(), set(), set()
    )
    assert "not accessible" in proposal.rejected


def test_saturated_signature_is_rejected():
    from alpha_agent.brain.shapes import shape_signature_of, validate_shape

    saturated = {shape_signature_of("group=subindustry|nanfill=0|multi=0|xf=trend|tags=price")}
    proposal = validate_shape(
        "group_neutralize(rank(-ts_rank({signal}, 120)), subindustry)", _catalog(), saturated, set()
    )
    assert "saturated" in proposal.rejected


def test_repeated_placeholder_is_allowed():
    from alpha_agent.brain.shapes import validate_shape

    proposal = validate_shape(
        "group_neutralize(rank({signal} / ts_mean({signal}, 60)), sector)",
        _catalog(),
        set(),
        set(),
    )
    assert proposal.rejected == ""
    assert proposal.signature


def test_materialize_fills_every_occurrence():
    from alpha_agent.brain.shapes import materialize

    assert materialize("rank({signal} / ts_mean({signal}, 20))", "x") == "rank(x / ts_mean(x, 20))"


def test_propose_shapes_keeps_only_valid_skeletons():
    from alpha_agent.brain.shapes import propose_shapes

    client = _FakeClient(
        {
            "shapes": [
                {
                    "skeleton": "group_neutralize(rank(ts_corr({signal}, close, 40)), sector)",
                    "mechanism": "interaction with price",
                    "why_new": "correlation not level",
                    "expected_speed": "medium",
                },
                {
                    "skeleton": "group_neutralize(rank(-ts_rank({signal}, 250)), subindustry)",
                    "mechanism": "reversal",
                    "why_new": "x",
                    "expected_speed": "fast",
                },
            ]
        }
    )
    accepted, detail = propose_shapes(client, n_shapes=2, catalog=_catalog(), registry={})
    assert len(accepted) == 1
    assert detail["summary"]["n_rejected"] == 1
    assert accepted[0].mechanism == "interaction with price"


def test_propose_shapes_deduplicates_identical_skeletons():
    from alpha_agent.brain.shapes import propose_shapes

    skeleton = "group_neutralize(rank(ts_corr({signal}, close, 40)), sector)"
    client = _FakeClient({"shapes": [{"skeleton": skeleton}, {"skeleton": skeleton}]})
    accepted, _ = propose_shapes(client, n_shapes=2, catalog=_catalog(), registry={})
    assert len(accepted) == 1


def test_job_writer_preserves_the_planned_decay():
    from alpha_agent.brain.planner import actions_to_jobs

    action = {
        "kind": "repair",
        "field_id": "news_max_dn_ret",
        "expression": "group_neutralize(rank(-ts_rank(news_max_dn_ret, 500)), subindustry)",
        "decay": 16,
        "label": "w500_d16_neg",
        "reason": "raise decay",
        "lever": "raise_decay",
        "alpha_id": "A1",
        "evidence": {},
    }
    jobs = actions_to_jobs({"actions": [action]}, {}, limit=1)["jobs"]
    assert len(jobs) == 1
    assert jobs[0]["settings"]["decay"] == 16
    assert jobs[0]["job_id"].endswith("w500_d16_neg")


# --- field classification ------------------------------------------------


def _series(values: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    return {
        key: {f"2020-01-{day:02d}": value for day, value in enumerate(row, start=1)}
        for key, row in values.items()
    }


def _alpha(alpha_id: str, sharpe: float, failing: list[str] | None = None) -> dict:
    checks = [{"name": name, "result": "FAIL"} for name in (failing or [])]
    checks.append({"name": "LOW_SHARPE", "result": "PASS", "value": sharpe})
    return {"id": alpha_id, "metrics": {"sharpe": sharpe}, "checks": checks}


def _state(alpha_ids: list[str]):
    from alpha_agent.brain.family_ledger import FieldState

    return FieldState(field_id="f", alpha_ids=list(alpha_ids))


def test_field_with_every_attempt_occupied_is_dead():
    from alpha_agent.brain.planner import classify_field

    by_id = {"a": _alpha("a", 1.5), "b": _alpha("b", 1.2), "shipped": _alpha("shipped", 1.4)}
    series = _series(
        {
            "a": [1.0, 2.0, 3.0, 4.0, 5.0] * 8,
            "b": [1.0, 2.0, 3.0, 4.0, 5.0] * 8,
            "shipped": [1.0, 2.0, 3.0, 4.0, 5.0] * 8,
        }
    )
    status, detail = classify_field(_state(["a", "b"]), by_id, series, ["shipped"], 0.70)
    assert status == "dead"
    assert detail["independent"] == []


def test_field_with_an_independent_but_failing_alpha_is_unproven():
    from alpha_agent.brain.planner import classify_field

    by_id = {
        "occupied": _alpha("occupied", 1.5),
        "independent": _alpha("independent", 0.4, ["LOW_SHARPE", "LOW_FITNESS"]),
        "shipped": _alpha("shipped", 1.4),
    }
    series = _series(
        {
            "occupied": [1.0, 2.0, 3.0, 4.0, 5.0] * 8,
            "shipped": [1.0, 2.0, 3.0, 4.0, 5.0] * 8,
            # Uncorrelated with the pool, so it counts as independent.
            "independent": [float((index * 7) % 13) for index in range(40)],
        }
    )
    status, detail = classify_field(
        _state(["occupied", "independent"]), by_id, series, ["shipped"], 0.70
    )
    assert status == "unproven"
    assert detail["independent"] == ["independent"]
    assert detail["passing"] == []


def test_field_with_an_independent_passing_alpha_is_viable():
    from alpha_agent.brain.planner import classify_field

    by_id = {
        "occupied": _alpha("occupied", 1.5),
        "winner": _alpha("winner", 1.3),
        "shipped": _alpha("shipped", 1.4),
    }
    series = _series(
        {
            "occupied": [1.0, 2.0, 3.0, 4.0, 5.0] * 8,
            "shipped": [1.0, 2.0, 3.0, 4.0, 5.0] * 8,
            "winner": [float((index * 7) % 13) for index in range(40)],
        }
    )
    status, detail = classify_field(_state(["occupied", "winner"]), by_id, series, ["shipped"], 0.70)
    assert status == "viable"
    assert detail["passing"] == ["winner"]


def test_a_submitted_alpha_never_counts_as_independent():
    from alpha_agent.brain.planner import classify_field

    by_id = {"self": _alpha("self", 1.5)}
    series = _series({"self": [1.0, 2.0, 3.0, 4.0, 5.0] * 8})
    # The field's only attempt is itself in the pool.
    status, detail = classify_field(_state(["self"]), by_id, series, ["self"], 0.70)
    assert status == "dead"
    assert detail["independent"] == []


def test_plan_closures_only_kills_dead_fields():
    from alpha_agent.brain.family_ledger import FamilyLedger, FieldState
    from alpha_agent.brain.planner import plan_closures

    registry = {
        "alphas": [
            _alpha("dead1", 1.5),
            _alpha("dead2", 1.2),
            _alpha("open", 0.4, ["LOW_SHARPE"]),
            _alpha("shipped", 1.4),
        ]
    }
    series = _series(
        {
            "dead1": [1.0, 2.0, 3.0, 4.0, 5.0] * 8,
            "dead2": [1.0, 2.0, 3.0, 4.0, 5.0] * 8,
            "shipped": [1.0, 2.0, 3.0, 4.0, 5.0] * 8,
            "open": [float((index * 7) % 13) for index in range(40)],
        }
    )
    ledger = FamilyLedger(
        {
            "dead_field": FieldState(field_id="dead_field", alpha_ids=["dead1", "dead2"]),
            "open_field": FieldState(field_id="open_field", alpha_ids=["open"]),
        }
    )
    actions = plan_closures(registry, {"fields": []}, ledger, series, ["shipped"])
    killed = {action.field_id for action in actions}
    assert killed == {"dead_field"}


def test_a_previously_killed_field_is_reopened_when_it_stops_being_dead():
    from alpha_agent.brain.family_ledger import KILLED, FamilyLedger, FieldState
    from alpha_agent.brain.planner import plan

    registry = {
        "alphas": [
            _alpha("a1", 1.5, ["LOW_FITNESS"]),
            _alpha("shipped", 1.4),
        ]
    }
    # The field's only attempt used to be occupied; now it is not.
    series = _series(
        {
            "a1": [float((index * 7) % 13) for index in range(40)],
            "shipped": [1.0, 2.0, 3.0, 4.0, 5.0] * 8,
        }
    )
    ledger = FamilyLedger(
        {"f": FieldState(field_id="f", alpha_ids=["a1"], status=KILLED, reason="old criterion")}
    )
    result = plan(
        registry,
        {"fields": [{"id": "f", "usable_matrix": True, "coverage": 1.0, "category": "X"}]},
        ledger,
        series=series,
        active=["shipped"],
        max_probes=0,
        use_ucb=False,
    )
    # The stored kill was re-derived, not trusted.
    assert not any(action["kind"] == "kill" and action["field_id"] == "f" for action in result["actions"])


def test_unproven_fields_are_reported_separately():
    from alpha_agent.brain.family_ledger import FamilyLedger, FieldState
    from alpha_agent.brain.planner import unproven_fields

    registry = {
        "alphas": [
            _alpha("weak", 0.4, ["LOW_SHARPE"]),
            _alpha("shipped", 1.4),
        ]
    }
    series = _series(
        {
            "weak": [float((index * 7) % 13) for index in range(40)],
            "shipped": [1.0, 2.0, 3.0, 4.0, 5.0] * 8,
        }
    )
    ledger = FamilyLedger({"f": FieldState(field_id="f", alpha_ids=["weak"])})
    assert unproven_fields(registry, ledger, series, ["shipped"]) == {"f"}


def test_shape_prompt_states_the_real_objective():
    # The old prompt rewarded novelty ("why_new") and never said what success
    # means, so the model optimised for being different rather than for passing
    # the checks that actually gate submission.
    from alpha_agent.brain.shapes import SHAPE_USER_PROMPT, build_system_prompt, prompt_facts

    registry = {
        "alphas": [
            {
                "id": "a1",
                "expression": "rank(close)",
                "checks": [
                    {"name": "LOW_SUB_UNIVERSE_SHARPE", "result": "FAIL"},
                    {"name": "CONCENTRATED_WEIGHT", "result": "FAIL"},
                ],
            }
        ]
    }
    system_prompt = build_system_prompt(prompt_facts(registry, _catalog()))
    assert "LOW_SUB_UNIVERSE_SHARPE" in system_prompt
    assert "CONCENTRATED_WEIGHT" in system_prompt
    assert "how_it_spreads" in SHAPE_USER_PROMPT
    assert "large_cap_behaviour" in SHAPE_USER_PROMPT
    # Novelty for its own sake is explicitly discouraged.
    assert "merely because it is different" in SHAPE_USER_PROMPT


def test_shape_prompt_does_not_claim_shapes_always_decorrelate():
    # Five controlled experiments contradicted the old claim that two shapes
    # over one field are necessarily different factors: on a weak field every
    # shape landed in the same range.
    from alpha_agent.brain.shapes import SHAPE_SYSTEM_PROMPT

    assert "cannot rescue a weak field" in SHAPE_SYSTEM_PROMPT


def test_shape_prompt_keeps_the_measured_dead_ends():
    from alpha_agent.brain.shapes import SHAPE_SYSTEM_PROMPT

    for dead_end in ("hump", "Neutralisation grouping", "fourth leg"):
        assert dead_end in SHAPE_SYSTEM_PROMPT


def test_shape_proposal_carries_the_new_fields():
    from alpha_agent.brain.shapes import ShapeProposal

    proposal = ShapeProposal(skeleton="rank({signal})")
    proposal.how_it_spreads = "outer rank spreads weights"
    proposal.large_cap_behaviour = "ts_rank is defined on any cap"
    payload = proposal.to_dict()
    assert payload["how_it_spreads"] == "outer rank spreads weights"
    assert payload["large_cap_behaviour"] == "ts_rank is defined on any cap"


def test_signature_independence_measured_from_the_registry():
    from alpha_agent.brain.shapes import signature_independence

    registry = {"alphas": []}
    series = {}
    for index in range(8):
        alpha_id = f"A{index}"
        registry["alphas"].append(
            {
                "id": alpha_id,
                "expression": f"group_neutralize(rank(-ts_rank(close, {100 + index})), subindustry)",
            }
        )
        # Every alpha moves independently of the others.
        series[alpha_id] = {
            f"2020-01-{day:02d}": float((day * (index + 3)) % 17) for day in range(1, 31)
        }
    catalog = {"fields": [{"id": "close", "semantic_tags": ["price"]}]}
    rates = signature_independence(registry, series, catalog, sample=8)
    assert rates
    assert max(rates.values()) > 0.5


def test_diverse_signature_survives_the_submitted_check():
    # A submitted alpha sharing the signature is not evidence of correlation
    # when the signature's measured within-group pairs are mostly independent.
    from alpha_agent.brain.shapes import validate_shape

    catalog = {
        "fields": [
            {"id": "close", "type": "MATRIX", "usable_matrix": True, "coverage": 1.0},
            {"id": "volume", "type": "MATRIX", "usable_matrix": True, "coverage": 1.0},
        ]
    }
    # Not the canonical shape, so the canonical guard does not fire first.
    skeleton = "group_neutralize(rank(ts_rank({signal}, 20)) + rank(ts_rank({signal}, 120)), subindustry)"
    proposal = validate_shape(
        skeleton,
        catalog,
        saturated=set(),
        submitted={"group=subindustry|nanfill=0|multi=0|xf=trend"},
        independence={"group=subindustry|nanfill=0|multi=0|xf=trend": 0.8},
    )
    assert proposal.rejected == ""
    assert proposal.relaxed == "submitted"
    assert proposal.signature_independence == 0.8


def test_occupied_signature_is_still_rejected():
    from alpha_agent.brain.shapes import validate_shape

    catalog = {
        "fields": [
            {"id": "close", "type": "MATRIX", "usable_matrix": True, "coverage": 1.0},
        ]
    }
    skeleton = "group_neutralize(rank(ts_rank({signal}, 20)) + rank(ts_rank({signal}, 120)), subindustry)"
    proposal = validate_shape(
        skeleton,
        catalog,
        saturated=set(),
        submitted={"group=subindustry|nanfill=0|multi=0|xf=trend"},
        independence={"group=subindustry|nanfill=0|multi=0|xf=trend": 0.05},
    )
    assert proposal.rejected
    assert "submitted pool" in proposal.rejected


def test_exhausted_field_is_closed():
    from alpha_agent.brain.family_ledger import FieldState
    from alpha_agent.brain.planner import classify_field

    by_id = {}
    series = {}
    for index in range(10):
        alpha_id = f"A{index}"
        by_id[alpha_id] = {
            "id": alpha_id,
            "date_created": f"2026-01-{index + 1:02d}",
            "metrics": {"sharpe": 1.2},
            "checks": [{"name": "LOW_SHARPE", "result": "FAIL"}],
        }
        # All recent attempts sit inside the pool.
        series[alpha_id] = {f"2020-01-{day:02d}": float(day) for day in range(1, 31)}
    # One older attempt is independent, so the field is not simply dead.
    series["A0"] = {f"2020-01-{day:02d}": float((day * 7) % 13) for day in range(1, 31)}
    shipped = {f"A{index}" for index in range(2, 10)}
    state = FieldState(field_id="f", alpha_ids=[f"A{index}" for index in range(10)])
    status, detail = classify_field(state, by_id, series, sorted(shipped), 0.70)
    assert status == "exhausted"
    assert detail["recent_occupied"] == detail["recent_window"]


def _shape_catalog(*field_ids: str) -> dict:
    return {
        "fields": [
            {"id": field_id, "usable_matrix": True, "coverage": 1.0, "semantic_tags": ["other"]}
            for field_id in field_ids
        ]
    }


def test_shape_candidates_prefer_exhausted_but_strong_fields():
    # The canonical levers and a proposed skeleton are different levers, so the
    # best shape target is a field with real signal whose cheap levers are spent.
    from alpha_agent.brain.family_ledger import FieldState, FamilyLedger
    from alpha_agent.brain.planner import shape_candidate_fields

    by_id = {}
    series = {}
    shipped = []

    def add(field: str, alpha_id: str, sharpe: float, occupied: bool, day: int, solo: bool = True) -> None:
        expression = f"group_neutralize(rank(-ts_rank({field}, 250)), subindustry)"
        if not solo:
            expression = f"rank(ts_rank({field}, 250)) + rank(ts_rank(other_field, 250))"
        by_id[alpha_id] = {
            "id": alpha_id,
            "date_created": f"2026-01-{day:02d}",
            "expression": expression,
            "metrics": {"sharpe": sharpe},
            "checks": [{"name": "LOW_SHARPE", "result": "FAIL"}],
        }
        if occupied:
            series[alpha_id] = {f"2020-01-{d:02d}": float(d) for d in range(1, 31)}
            shipped.append(alpha_id)
        else:
            series[alpha_id] = {f"2020-01-{d:02d}": float((d * 7) % 13) for d in range(1, 31)}

    # Exhausted: six attempts, all inside the pool, but strong on its own.
    for index in range(6):
        add("strong_exhausted", f"S{index}", 2.1, True, index + 1)
    # Strong but its levers have not been exhausted.
    for index in range(6):
        add("strong_open", f"O{index}", 1.9, index < 3, index + 1)
    # Weak on its own: a shape cannot rescue it.
    for index in range(6):
        add("weak", f"W{index}", 0.4, True, index + 1)
    # Strong only as one leg of a composite. Its standalone strength is unknown,
    # so it must not be ranked on the composite's Sharpe.
    for index in range(6):
        add("composite_only", f"C{index}", 2.4, True, index + 1, solo=False)

    ledger = FamilyLedger(
        {
            "strong_exhausted": FieldState(
                field_id="strong_exhausted", alpha_ids=[f"S{i}" for i in range(6)]
            ),
            "strong_open": FieldState(
                field_id="strong_open", alpha_ids=[f"O{i}" for i in range(6)]
            ),
            "weak": FieldState(field_id="weak", alpha_ids=[f"W{i}" for i in range(6)]),
            "composite_only": FieldState(
                field_id="composite_only", alpha_ids=[f"C{i}" for i in range(6)]
            ),
            "untested": FieldState(field_id="untested", alpha_ids=[]),
        }
    )
    catalog = _shape_catalog(
        "strong_exhausted", "strong_open", "weak", "composite_only", "other_field"
    )
    rows = shape_candidate_fields(
        {"alphas": list(by_id.values())}, ledger, series, shipped, catalog=catalog
    )
    fields = [row["field_id"] for row in rows]
    assert "weak" not in fields, "a field with no signal is not worth a shape"
    assert "untested" not in fields, "an untested field has no demonstrated signal"
    assert "composite_only" not in fields, "a composite's Sharpe is not standalone strength"
    assert fields[0] == "strong_exhausted"
    assert rows[0]["tier"] == 0
    assert rows[0]["standalone_samples"] == 6


def test_exhaustion_window_is_five():
    from alpha_agent.brain import planner

    # Five triggers 98.0% of the time against 98.5% for eight over 2108 measured
    # cases, so the shorter window closes a field sooner at negligible cost.
    assert planner.EXHAUSTION_WINDOW == 5
    assert planner.EXHAUSTION_MIN_ATTEMPTS == 5


def test_closing_a_field_leaves_it_open_for_a_new_shape():
    # Saturation is a property of a (field, lever class) pair. Closing a field
    # for the canonical levers must not remove it from the shape candidates.
    from alpha_agent.brain.family_ledger import KILLED, FieldState, FamilyLedger
    from alpha_agent.brain.planner import shape_candidate_fields

    by_id = {}
    series = {}
    shipped = []
    for index in range(6):
        alpha_id = f"A{index}"
        by_id[alpha_id] = {
            "id": alpha_id,
            "date_created": f"2026-01-{index + 1:02d}",
            "expression": "group_neutralize(rank(-ts_rank(f, 250)), subindustry)",
            "metrics": {"sharpe": 2.0},
            "checks": [{"name": "LOW_SHARPE", "result": "FAIL"}],
        }
        series[alpha_id] = {f"2020-01-{d:02d}": float(d) for d in range(1, 31)}
        shipped.append(alpha_id)
    ledger = FamilyLedger(
        {"f": FieldState(field_id="f", alpha_ids=[f"A{i}" for i in range(6)], status=KILLED)}
    )
    rows = shape_candidate_fields(
        {"alphas": list(by_id.values())}, ledger, series, shipped, catalog=_shape_catalog("f")
    )
    assert [row["field_id"] for row in rows] == ["f"]


class _RecordingClient:
    def __init__(self, payload):
        self.payload = payload
        self.messages = []
        self.kwargs = {}

    def chat(self, messages, **kwargs):
        self.messages = messages
        self.kwargs = kwargs
        return json.dumps(self.payload), _FakeUsage()


def test_record_shape_jobs_persists_only_shape_kinds(tmp_path):
    from alpha_agent.brain.shapes import load_shape_history, record_shape_jobs

    path = tmp_path / "shape_history.json"
    jobs = [
        {
            "kind": "shape",
            "expression": "rank(close)",
            "family": "close",
            "scan": {"skeleton": "rank({signal})", "signature": "s1", "complexity": "simple"},
        },
        {"kind": "probe", "expression": "rank(volume)", "family": "volume", "scan": {}},
    ]
    assert record_shape_jobs(jobs, path=path) == 1
    assert record_shape_jobs(jobs, path=path) == 0
    history = load_shape_history(path)
    assert len(history) == 1
    assert history[0]["skeleton"] == "rank({signal})"
    assert history[0]["field"] == "close"


def test_shape_track_record_joins_proposals_to_outcomes():
    from alpha_agent.brain.shapes import shape_track_record

    registry = {
        "alphas": [
            {
                "id": "a1",
                "expression": "rank(close)",
                "metrics": {"sharpe": 1.4, "fitness": 1.1},
                "checks": [{"name": "LOW_SHARPE", "result": "PASS"}],
                "checks_pass_all": True,
            },
            {
                "id": "a2",
                "expression": "rank(volume)",
                "metrics": {"sharpe": 0.2},
                "checks": [{"name": "LOW_SHARPE", "result": "FAIL"}],
                "checks_pass_all": False,
            },
        ]
    }
    history = [
        {"expression": "rank(volume)", "skeleton": "rank({signal})", "field": "volume"},
        {"expression": "rank(close)", "skeleton": "rank({signal})", "field": "close"},
        {"expression": "rank(missing)", "skeleton": "rank({signal})", "field": "missing"},
    ]
    rows = shape_track_record(registry, history)
    assert [row["field"] for row in rows] == ["close", "volume"]
    assert rows[0]["passed"] is True
    assert rows[1]["failures"] == ["LOW_SHARPE"]


def test_prompt_facts_are_computed_from_the_registry():
    from alpha_agent.brain.shapes import build_system_prompt, prompt_facts

    registry = {
        "alphas": [
            {
                "id": "a1",
                "expression": "rank(ts_rank(close, 20))",
                "status": "ACTIVE",
                "checks": [{"name": "LOW_FITNESS", "result": "FAIL"}],
                "checks_pass_all": False,
            },
            {
                "id": "a2",
                "expression": "rank(volume)",
                "checks": [{"name": "LOW_SHARPE", "result": "FAIL"}],
                "checks_pass_all": False,
            },
        ]
    }
    facts = prompt_facts(registry, _catalog())
    assert facts["N_ALPHAS"] == "2"
    assert facts["N_SUBMITTED"] == "1"
    assert facts["TS_RANK_SHARE"] == "100%"
    assert "LOW_FITNESS" in facts["FAILURE_BULLETS"]
    prompt = build_system_prompt(facts)
    assert "<<" not in prompt
    assert "Across 2 simulated alphas" in prompt


def test_propose_shapes_shows_the_model_its_own_track_record():
    from alpha_agent.brain.shapes import propose_shapes

    client = _RecordingClient({"shapes": [{"skeleton": "rank(ts_corr({signal}, close, 40))"}]})
    propose_shapes(
        client,
        n_shapes=1,
        catalog=_catalog(),
        registry={},
        track_record=[
            {
                "skeleton": "rank({signal})",
                "field": "close",
                "control": False,
                "sharpe": 0.12,
                "fitness": 0.01,
                "failures": ["LOW_SHARPE"],
                "passed": False,
            }
        ],
    )
    user_prompt = client.messages[-1]["content"]
    assert "rank({signal}) on close" in user_prompt
    assert "LOW_SHARPE" in user_prompt


def test_render_history_lists_every_alpha_oldest_first():
    from alpha_agent.brain.shapes import render_history

    registry = {
        "alphas": [
            {
                "id": "later",
                "date_created": "2026-12-10T00:00:00",
                "expression": "rank(volume)",
                "metrics": {"sharpe": 0.5, "fitness": 0.2, "turnover": 0.3},
                "checks": [{"name": "LOW_SHARPE", "result": "FAIL"}],
                "checks_pass_all": False,
            },
            {
                "id": "earlier",
                "date_created": "2026-12-01T00:00:00",
                "expression": "rank(close)",
                "metrics": {"sharpe": 1.6, "fitness": 1.1, "turnover": 0.2},
                "checks": [{"name": "LOW_SHARPE", "result": "PASS"}],
                "checks_pass_all": True,
            },
            {"id": "blank", "expression": "   "},
        ]
    }
    lines = render_history(registry).splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("earlier |")
    assert lines[1].startswith("later |")
    assert "PASS" in lines[0]
    assert "FAIL LOW_SHARPE" in lines[1]


def test_shape_track_record_is_not_truncated_by_default():
    from alpha_agent.brain.shapes import shape_track_record

    registry = {
        "alphas": [
            {
                "id": f"a{index}",
                "expression": f"rank(close{index})",
                "metrics": {"sharpe": float(index)},
                "checks": [],
                "checks_pass_all": False,
            }
            for index in range(20)
        ]
    }
    history = [
        {"expression": f"rank(close{index})", "skeleton": "rank({signal})", "field": "close"}
        for index in range(20)
    ]
    assert len(shape_track_record(registry, history)) == 20


def test_propose_shapes_sends_the_whole_history_and_no_token_ceiling():
    from alpha_agent.brain.shapes import propose_shapes

    registry = {
        "alphas": [
            {
                "id": "a1",
                "date_created": "2026-12-01T00:00:00",
                "expression": "rank(close)",
                "metrics": {"sharpe": 1.6, "fitness": 1.1, "turnover": 0.2},
                "checks": [],
                "checks_pass_all": True,
            },
            {
                "id": "a2",
                "date_created": "2026-12-02T00:00:00",
                "expression": "rank(volume)",
                "metrics": {"sharpe": 0.4, "fitness": 0.2, "turnover": 0.3},
                "checks": [{"name": "LOW_SHARPE", "result": "FAIL"}],
                "checks_pass_all": False,
            },
        ]
    }
    client = _RecordingClient({"shapes": [{"skeleton": "rank(ts_corr({signal}, close, 40))"}]})
    propose_shapes(client, n_shapes=1, catalog=_catalog(), registry=registry)
    user_prompt = client.messages[-1]["content"]
    assert "a1 | rank(close)" in user_prompt
    assert "a2 | rank(volume)" in user_prompt
    assert client.kwargs["max_tokens"] is None
    assert client.kwargs["reasoning_effort"] == "max"


def test_render_history_marks_the_pool_and_the_measured_self_correlation():
    from alpha_agent.brain.shapes import render_history

    registry = {
        "alphas": [
            {
                "id": "pool",
                "date_created": "2026-12-01T00:00:00",
                "status": "ACTIVE",
                "expression": "rank(close)",
                "metrics": {"sharpe": 1.6, "fitness": 1.1, "turnover": 0.2},
                "checks": [{"name": "SELF_CORRELATION", "result": "PASS", "value": 0.3, "limit": 0.7}],
                "checks_pass_all": True,
            },
            {
                "id": "blocked",
                "date_created": "2026-12-02T00:00:00",
                "expression": "rank(volume)",
                "metrics": {"sharpe": 1.8, "fitness": 1.1, "turnover": 0.2},
                "checks": [{"name": "SELF_CORRELATION", "result": "FAIL", "value": 0.9247, "limit": 0.7}],
                "checks_pass_all": False,
            },
        ]
    }
    lines = render_history(registry).splitlines()
    assert lines[0].startswith("pool [SUBMITTED] |")
    assert "selfcorr 0.3000/0.70" in lines[0]
    assert "[SUBMITTED]" not in lines[1]
    assert "selfcorr 0.9247/0.70" in lines[1]


def test_bottleneck_ignores_candidates_that_never_reached_the_last_gate():
    from alpha_agent.brain.shapes import bottleneck_report

    registry = {
        "alphas": [
            # Fails an early check, so the platform never evaluated the last one.
            {
                "id": "early",
                "expression": "rank(close)",
                "checks": [
                    {"name": "LOW_FITNESS", "result": "FAIL", "value": 0.9, "limit": 1.0},
                    {"name": "SELF_CORRELATION", "result": "PENDING"},
                ],
            },
            {
                "id": "late1",
                "expression": "rank(volume)",
                "checks": [
                    {"name": "LOW_FITNESS", "result": "PASS", "value": 1.2, "limit": 1.0},
                    {"name": "SELF_CORRELATION", "result": "FAIL", "value": 0.95, "limit": 0.7},
                ],
            },
            {
                "id": "late2",
                "expression": "rank(open)",
                "checks": [
                    {"name": "LOW_FITNESS", "result": "PASS", "value": 1.2, "limit": 1.0},
                    {"name": "SELF_CORRELATION", "result": "FAIL", "value": 0.75, "limit": 0.7},
                ],
            },
        ]
    }
    report = bottleneck_report(registry)
    assert report["check"] == "SELF_CORRELATION"
    assert report["n_blocked"] == 2
    assert report["n_evaluated"] == 2
    assert report["n_unresolved"] == 1
    # Nearest to the limit first, so the model sees what comes closest.
    assert [row["id"] for row in report["blocked"]] == ["late2", "late1"]


def test_bottleneck_follows_the_registry_when_another_check_blocks():
    from alpha_agent.brain.shapes import bottleneck_report, render_bottleneck

    registry = {
        "alphas": [
            {
                "id": "a",
                "status": "ACTIVE",
                "expression": "rank(close)",
                "metrics": {"sharpe": 1.6, "fitness": 1.1},
                "checks": [{"name": "LOW_SHARPE", "result": "PASS", "value": 1.6, "limit": 1.25}],
                "checks_pass_all": True,
            },
            {
                "id": "b",
                "expression": "rank(volume)",
                "metrics": {"sharpe": 1.4, "fitness": 0.8},
                "checks": [
                    {"name": "LOW_SHARPE", "result": "PASS", "value": 1.4, "limit": 1.25},
                    {"name": "LOW_FITNESS", "result": "FAIL", "value": 0.8, "limit": 1.0},
                ],
            },
        ]
    }
    report = bottleneck_report(registry)
    assert report["check"] == "LOW_FITNESS"
    text = render_bottleneck(report)
    assert "LOW_FITNESS" in text
    assert "rank(close)" in text


def _probe_catalog():
    def entry(field_id, dataset, category, coverage=0.9, usable=True, users=100):
        return {
            "id": field_id,
            "usable_matrix": usable,
            "coverage": coverage,
            "category": category,
            "dataset": dataset,
            "user_count": users,
        }

    return {
        "fields": [
            *[entry(f"a{i}", "Analyst Estimate", "Analyst") for i in range(10)],
            entry("a_best", "Analyst Estimate", "Analyst", users=100000),
            *[entry(f"b{i}", "Report Footnotes", "Fundamental") for i in range(10)],
            entry("sparse", "Analyst Estimate", "Analyst", coverage=0.2),
            entry("unusable", "Analyst Estimate", "Analyst", usable=False),
        ]
    }


def test_search_space_counts_eligible_probed_and_unprobed():
    from alpha_agent.brain.family_ledger import FamilyLedger, FieldState
    from alpha_agent.brain.planner import search_space

    ledger = FamilyLedger({"a0": FieldState(field_id="a0", alpha_ids=["x"])})
    space = search_space(_probe_catalog(), ledger, min_coverage=0.6)
    assert space["Analyst Estimate"] == {"eligible": 11, "probed": 1, "unprobed": 10}
    assert space["Report Footnotes"] == {"eligible": 10, "probed": 0, "unprobed": 10}
    # A sparse or unusable field is not searchable at all.
    assert sum(row["eligible"] for row in space.values()) == 21


def test_allocate_slots_caps_any_single_dataset():
    from alpha_agent.brain.planner import allocate_slots

    allocation = allocate_slots({"big": 100, "small": 10}, slots=8, cap_fraction=0.5)
    assert sum(allocation.values()) == 8
    assert allocation["big"] <= 4
    assert allocation["small"] >= 1


def test_allocate_slots_never_exceeds_the_fields_a_dataset_has():
    from alpha_agent.brain.planner import allocate_slots

    assert allocate_slots({"tiny": 3}, slots=8, cap_fraction=0.5) == {"tiny": 3}


def test_plan_probes_spreads_slots_by_unprobed_mass():
    from alpha_agent.brain.family_ledger import FamilyLedger
    from alpha_agent.brain.planner import plan_probes

    actions = plan_probes(_probe_catalog(), FamilyLedger({}), limit=4, min_coverage=0.6)
    by_dataset: dict[str, set[str]] = {}
    for action in actions:
        by_dataset.setdefault(action.evidence["dataset"], set()).add(action.field_id)
    # Two equally sized datasets under a 50% cap take two fields each.
    assert {name: len(ids) for name, ids in by_dataset.items()} == {
        "Analyst Estimate": 2,
        "Report Footnotes": 2,
    }
    # Within a dataset the score still decides which field is opened.
    assert "a_best" in by_dataset["Analyst Estimate"]


def test_near_misses_are_the_ones_short_of_a_single_check():
    from alpha_agent.brain.shapes import near_miss_report, render_near_misses

    registry = {
        "alphas": [
            {
                "id": "close",
                "expression": "rank(close)",
                "metrics": {"sharpe": 1.6, "fitness": 0.99},
                "checks": [{"name": "LOW_FITNESS", "result": "FAIL", "value": 0.99, "limit": 1.0}],
            },
            {
                "id": "far",
                "expression": "rank(volume)",
                "metrics": {"sharpe": 1.2, "fitness": 0.4},
                "checks": [{"name": "LOW_FITNESS", "result": "FAIL", "value": 0.4, "limit": 1.0}],
            },
            {
                "id": "two",
                "expression": "rank(open)",
                "metrics": {"sharpe": 1.2, "fitness": 0.99},
                "checks": [
                    {"name": "LOW_FITNESS", "result": "FAIL", "value": 0.99, "limit": 1.0},
                    {"name": "LOW_SHARPE", "result": "FAIL", "value": 1.2, "limit": 1.25},
                ],
            },
            {
                "id": "bottleneck",
                "expression": "rank(high)",
                "metrics": {"sharpe": 1.6, "fitness": 1.1},
                "checks": [
                    {"name": "SELF_CORRELATION", "result": "FAIL", "value": 0.71, "limit": 0.7}
                ],
            },
        ]
    }
    rows = near_miss_report(registry, exclude_check="SELF_CORRELATION")
    assert [row["id"] for row in rows] == ["close"]
    text = render_near_misses(rows)
    assert "LOW_FITNESS" in text
    assert "1% short" in text


def test_near_misses_flag_a_candidate_the_platform_never_finished_evaluating():
    from alpha_agent.brain.shapes import near_miss_report, render_near_misses

    registry = {
        "alphas": [
            {
                "id": "unfinished",
                "expression": "rank(close)",
                "metrics": {"sharpe": 1.6, "fitness": 0.99},
                "checks": [
                    {"name": "LOW_FITNESS", "result": "FAIL", "value": 0.99, "limit": 1.0},
                    {"name": "SELF_CORRELATION", "result": "PENDING"},
                ],
            }
        ]
    }
    rows = near_miss_report(registry)
    assert rows[0]["unmeasured"] is True
    assert "never evaluated" in render_near_misses(rows)


def test_ledger_counts_a_field_the_platform_renamed_as_tried(tmp_path):
    from alpha_agent.brain.family_ledger import build_ledger_from_registry

    registry = {
        "alphas": [
            {
                "id": "A1",
                "expression": "rank(canonical_field)",
                "submitted_expression": "rank(alias_field)",
                "metrics": {"sharpe": 1.2, "fitness": 1.1},
            }
        ]
    }
    catalog = {
        "fields": [
            {"id": "alias_field", "usable_matrix": True, "coverage": 1.0},
            {"id": "canonical_field", "usable_matrix": True, "coverage": 1.0},
        ]
    }
    fields = {
        "rank(alias_field)": ["alias_field"],
        "rank(canonical_field)": ["canonical_field"],
    }
    ledger = build_ledger_from_registry(
        registry,
        catalog,
        lambda expression: fields.get(expression, []),
        path=tmp_path / "ledger.json",
    )
    # Without the submitted form the aliased field would stay untested and be
    # probed again every cycle.
    assert ledger.get("alias_field") is not None
    assert ledger.get("alias_field").alpha_ids == ["A1"]
    assert ledger.get("canonical_field") is not None
