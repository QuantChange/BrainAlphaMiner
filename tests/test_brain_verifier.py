from __future__ import annotations

from alpha_agent.brain.verifier import verify_expression


def test_verifier_accepts_simple_brain_expression():
    report = verify_expression("ts_rank(operating_income / cap, 125)")
    assert report["passed"] is True
    assert report["errors"] == []
    assert report["expression_hash"]
    assert report["complexity"]["operators"] >= 1


def test_verifier_rejects_local_dsl_and_negative_window():
    report = verify_expression("mean(close, 20) + ts_delay(close, -5)")
    assert report["passed"] is False
    assert "SYNTAX_ERROR" in report["codes"]
    assert report["repair_actions"]


# An explicit catalog keeps this test independent of artifacts/brain/field_catalog.json,
# which is gitignored. Without one the verifier can only warn that a field is
# unknown, because it has nothing to check the field against.
TEST_CATALOG = {
    "fields": [
        {"id": "close", "type": "MATRIX", "usable_matrix": True, "semantic_tags": ["price"]},
        {"id": "assets", "type": "MATRIX", "usable_matrix": True, "semantic_tags": ["balance_sheet"]},
        {"id": "cap", "type": "MATRIX", "usable_matrix": True, "semantic_tags": ["value"]},
    ]
}


def test_verifier_flags_duplicate_and_unknown_fields():
    registry = {"alphas": [{"id": "A1", "expression": "rank(close)"}]}
    duplicate = verify_expression("rank(close)", registry=registry, catalog=TEST_CATALOG)
    assert duplicate["passed"] is False
    assert "DUPLICATE_FAMILY" in duplicate["codes"]
    cached = verify_expression("rank(close)", registry=registry, allow_existing=True, catalog=TEST_CATALOG)
    assert cached["passed"] is True
    assert "DUPLICATE_FAMILY" in cached["codes"]
    unknown = verify_expression("rank(close) + mystery_field", registry=registry, catalog=TEST_CATALOG)
    assert "FIELD_NOT_FOUND" in unknown["codes"]
    assert unknown["passed"] is False
    invalid_income = verify_expression("rank(net_income / assets)", catalog=TEST_CATALOG)
    assert "FIELD_NOT_FOUND" in invalid_income["codes"]
    assert any("net_income" in error for error in invalid_income["errors"])


def test_verifier_only_warns_when_no_catalog_is_available():
    # A fresh clone has no field catalog, so an unknown field cannot be an
    # error: there is nothing to check it against. The code is still reported
    # so the caller can act on it.
    report = verify_expression("rank(close) + mystery_field", catalog={"fields": []})
    assert "FIELD_NOT_FOUND" in report["codes"]
    assert report["passed"] is True
    assert any("mystery_field" in warning for warning in report["warnings"])


def test_verifier_rejects_operators_that_do_not_exist_on_brain():
    # These five were in the old hand-curated whitelist but return 404 on the
    # platform. BRAIN's real name for the covariance operator is ts_covariance.
    for expression in (
        "ts_cov(close, volume, 20)",
        "ts_ir(returns, 20)",
        "ts_min(close, 20)",
        "ts_max(close, 20)",
        "ts_median(close, 20)",
    ):
        report = verify_expression(expression)
        assert report["passed"] is False, expression
        assert "UNKNOWN_OPERATOR" in report["codes"], expression


def test_verifier_accepts_real_brain_operators():
    for expression in (
        "ts_covariance(close, volume, 20)",
        "ts_decay_linear(close, 20)",
        "ts_av_diff(close, 20)",
        "ts_arg_max(close, 20)",
        "ts_quantile(close, 60)",
        "ts_scale(close, 60)",
        "winsorize(rank(close), std=3)",
        "quantile(rank(close))",
        "normalize(close, useStd=true)",
        "group_rank(close, subindustry)",
        "ts_regression(close, volume, 60, rettype=2)",
        "rank(min(close, open))",
        "rank(max(close, open))",
        "hump(rank(close) + rank(volume), hump=0.01)",
    ):
        report = verify_expression(expression)
        assert report["passed"] is True, (expression, report["errors"])


def test_verifier_rejects_operators_locked_at_this_permission_level():
    # These exist on BRAIN and are documented, but the account cannot call them.
    for expression in (
        "rank(regression_neut(rank(close), rank(volume)))",
        "rank(vector_neut(rank(close), rank(volume)))",
        "rank(ts_returns(close, 20))",
        "rank(ts_skewness(returns, 60))",
        "rank(ts_kurtosis(returns, 60))",
        "rank(ts_decay_exp_window(close, 20, factor=0.7))",
        "clamp(rank(close), lower=-0.9, upper=0.9)",
        "rank(truncate(rank(close), maxPercent=0.05))",
        "rank(keep(rank(close), volume, 5))",
        "rank(tanh(close))",
        "rank(fraction(close))",
    ):
        report = verify_expression(expression)
        assert report["passed"] is False, expression
        assert "RESTRICTED_OPERATOR" in report["codes"], expression


def test_hump_requires_the_keyword_threshold():
    positional = verify_expression("hump(rank(close) + rank(volume), 0.01)")
    assert positional["passed"] is False
    assert any("positional" in error for error in positional["errors"])
    keyword = verify_expression("hump(rank(close) + rank(volume), hump=0.01)")
    assert keyword["passed"] is True
    assert keyword["errors"] == []



def test_verifier_checks_keyword_arguments():
    bad_keyword = verify_expression("ts_mean(close, 20, window=5)")
    assert bad_keyword["passed"] is False
    assert any("keyword" in error for error in bad_keyword["errors"])

    bad_rettype = verify_expression("ts_regression(close, volume, 60, rettype=99)")
    assert bad_rettype["passed"] is False
    assert any("rettype" in error for error in bad_rettype["errors"])

    bad_factor = verify_expression("ts_decay_exp_window(close, 20, factor=1.5)")
    assert bad_factor["passed"] is False
    assert any("factor" in error for error in bad_factor["errors"])


def test_verifier_checks_arity_including_nested_calls():
    too_few = verify_expression("ts_corr(close)")
    assert too_few["passed"] is False
    assert any("at least" in error for error in too_few["errors"])

    nested = verify_expression("rank(ts_regression(ts_rank(close, 20), ts_rank(volume, 20), 60, rettype=0))")
    assert nested["passed"] is True
    assert nested["errors"] == []


def test_group_argument_may_be_a_group_field():
    # subindustry is a GROUP field, which is exactly what group_rank wants.
    report = verify_expression("rank(group_rank(close, subindustry))")
    assert report["passed"] is True, report["errors"]
    assert report["errors"] == []


def test_trade_when_exit_condition_is_not_a_negative_window():
    # -1 is trade_when's always-false exit condition, the platform's own idiom.
    report = verify_expression("trade_when(volume > adv20, rank(close), -1)")
    assert report["passed"] is True
    assert report["errors"] == []


def test_keyword_argument_names_are_not_mistaken_for_fields():
    report = verify_expression("winsorize(rank(close) + rank(volume), std=3)")
    assert report["passed"] is True
    assert report["errors"] == []
    report = verify_expression("hump(rank(close) + rank(volume), hump=0.01)")
    assert report["passed"] is True
    assert report["errors"] == []

