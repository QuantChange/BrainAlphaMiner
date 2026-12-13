from __future__ import annotations

import re
from typing import Any

from alpha_agent.brain.fields import load_catalog
from alpha_agent.brain.hashing import canonical_expression, expression_hash, settings_hash, trial_key
from alpha_agent.brain.lineage import expression_skeleton
from alpha_agent.brain.operators import (
    ACCESSIBLE_OPERATORS,
    GROUP_ARGUMENT_POSITION,
    KEYWORD_ARGS,
    KNOWN_OPERATORS,
    RESTRICTED_OPERATORS,
    TS_REGRESSION_RETTYPES,
    arity,
)

KNOWN_FIELDS = {
    "anl4_adjusted_netincome_ft",
    "anl4_cfo_flag",
    "anl4_ebitda_flag",
    "anl4_epsr_flag",
    "anl4_fcf_flag",
    "anl4_fs_detail_estimates_advanced_af_nd_netprofit_mean",
    "anl4_fs_detail_estimates_basic_qf_delay1_v4_nd_eps_mean",
    "anl4_fs_detail_estimates_basic_qf_delay1_v4_nd_sales_median",
    "anl4_netprofit_flag",
    "scl12_sentiment",
    "scl12_sentiment_fast_d1",
    "adv20",
    "assets",
    "bookvalue_ps",
    "cap",
    "capex",
    "cashflow_op",
    "close",
    "cogs",
    "current_assets",
    "current_liabilities",
    "debt",
    "ebitda",
    "enterprise_value",
    "eps",
    "equity",
    "historical_volatility_120",
    "high",
    "implied_volatility_call_30",
    "implied_volatility_call_120",
    "implied_volatility_put_30",
    "implied_volatility_put_120",
    "low",
    "open",
    "income",
    "income_beforeextra",
    "income_tax",
    "net_income_adjusted",
    "net_income_avg",
    "net_profit_loss",
    "net_profit_or_loss",
    "operating_income",
    "return_equity",
    "returns",
    "volume",
    "vwap",
}
PYTHON_ONLY = re.compile(r"\b(def|lambda|import|from|for|while|return|yield|class)\b")
# BRAIN has no bare delay/mean/std/sum. It does have min(x, y) and max(x, y),
# so those two must not be rejected as local-DSL leakage.
INVALID_LOCAL_OPERATOR = re.compile(r"(?<![A-Za-z0-9_])(delay|mean|std|sum)\s*\(")
CALL_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(")
IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
TS_CALL_RE = re.compile(r"\b(ts_[A-Za-z_]+)\s*\(([^()]*)\)")
NEGATIVE_LOOKAHEAD_RE = re.compile(r"\b(ts_delay|ts_delta|ts_shift|shift|lead)\s*\([^,]+,\s*-\d+")
ASSIGNMENT_RE = re.compile(r"(?<![A-Za-z0-9_])=(?!=)")
RESERVED_WORDS = {"and", "else", "false", "if", "nan", "not", "or", "range", "true"}
KEYWORD_ARG_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=")
CALL_START_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(")
# BRAIN accepts semicolon-separated statements, so ``iv_diff = ...;`` defines a
# local variable that must not be treated as a data field.
STATEMENT_ASSIGNMENT_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)")


def _local_variables(expression: str) -> set[str]:
    """Names bound by a top-level ``name = ...`` statement."""
    names: set[str] = set()
    for statement in expression.split(";"):
        match = STATEMENT_ASSIGNMENT_RE.match(statement)
        if match:
            names.add(match.group(1))
    return names


def _iter_calls(expression: str):
    """Yield ``(name, argument_text)`` for every call, honouring nesting.

    A regex cannot see the argument text of ``clamp(rank(a) + rank(b), lower=0)``
    because the arguments contain parentheses. This scanner balances them and
    respects quotes, so nested calls are yielded individually.
    """
    for match in CALL_START_RE.finditer(expression):
        name = match.group(1)
        start = match.end()
        depth = 1
        quote: str | None = None
        index = start
        while index < len(expression) and depth:
            char = expression[index]
            if quote:
                if char == quote:
                    quote = None
            elif char in "'\"":
                quote = char
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
            index += 1
        if depth:
            continue
        yield name, expression[start : index - 1]


def _split_arguments(arguments: str) -> tuple[list[str], dict[str, str]]:
    """Split call argument text into positional and keyword arguments.

    Only top-level commas separate arguments, so a nested call keeps its own
    commas intact.
    """
    positional: list[str] = []
    keyword: dict[str, str] = {}
    depth = 0
    quote: str | None = None
    current: list[str] = []
    parts: list[str] = []
    for char in arguments:
        if quote:
            current.append(char)
            if char == quote:
                quote = None
            continue
        if char in "'\"":
            quote = char
            current.append(char)
        elif char in "([{":
            depth += 1
            current.append(char)
        elif char in ")]}":
            depth -= 1
            current.append(char)
        elif char == "," and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
    parts.append("".join(current))
    for part in parts:
        stripped = part.strip()
        if not stripped:
            continue
        match = KEYWORD_ARG_RE.match(stripped)
        if match:
            keyword[match.group(1)] = stripped[match.end() :].strip()
        else:
            positional.append(stripped)
    return positional, keyword




def _balanced(expression: str) -> bool:
    stack: list[str] = []
    quote: str | None = None
    for char in expression:
        if quote:
            if char == quote:
                quote = None
            continue
        if char in "'\"":
            quote = char
        elif char in "([{":
            stack.append(char)
        elif char in ")]}":
            if not stack:
                return False
            opening = stack.pop()
            if (opening, char) not in {("(", ")"), ("[", "]"), ("{", "}")}:
                return False
    return not stack and quote is None


def _complexity(expression: str) -> dict[str, int]:
    calls = CALL_RE.findall(expression)
    identifiers = [item for item in IDENT_RE.findall(expression) if item not in calls]
    depth = 0
    max_depth = 0
    for char in expression:
        if char == "(":
            depth += 1
            max_depth = max(max_depth, depth)
        elif char == ")":
            depth = max(0, depth - 1)
    return {
        "operators": len(calls),
        "fields": len(set(identifiers)),
        "max_depth": max_depth,
        "length": len(expression),
    }


def verify_expression(
    expression: str,
    settings: dict[str, Any] | None = None,
    registry: dict[str, Any] | None = None,
    allow_existing: bool = False,
    catalog: dict[str, Any] | None = None,
) -> dict[str, Any]:
    expression = canonical_expression(expression)
    errors: list[str] = []
    warnings: list[str] = []
    codes: list[str] = []

    if not expression:
        errors.append("expression is empty")
        codes.append("SYNTAX_ERROR")
    if not _balanced(expression):
        errors.append("parentheses, brackets, or quotes are unbalanced")
        codes.append("SYNTAX_ERROR")
    if PYTHON_ONLY.search(expression):
        errors.append("Python-only control syntax is not valid BRAIN Fast Expression")
        codes.append("SYNTAX_ERROR")
    if INVALID_LOCAL_OPERATOR.search(expression):
        errors.append("local DSL operator found; use BRAIN ts_* operators")
        codes.append("SYNTAX_ERROR")
    if NEGATIVE_LOOKAHEAD_RE.search(expression):
        errors.append("negative time shift can introduce look-ahead")
        codes.append("SYNTAX_ERROR")
    if ASSIGNMENT_RE.search(expression) and ";" not in expression:
        warnings.append("assignment detected; verify BRAIN accepts the assignment form")

    calls = CALL_RE.findall(expression)
    unknown_operators = sorted({call for call in calls if call not in KNOWN_OPERATORS})
    for call in unknown_operators:
        errors.append(f"operator is not in the BRAIN operator catalog: {call}")
        codes.append("UNKNOWN_OPERATOR")
    restricted_operators = sorted({call for call in calls if call in RESTRICTED_OPERATORS})
    for call in restricted_operators:
        errors.append(
            f"operator exists on BRAIN but is not accessible at this permission level: {call}"
        )
        codes.append("RESTRICTED_OPERATOR")
    parsed_calls = list(_iter_calls(expression))
    keyword_names: set[str] = set()
    grouping_arguments: set[str] = set()
    local_names = _local_variables(expression)
    for name, arguments in parsed_calls:
        positional, keyword = _split_arguments(arguments)
        keyword_names.update(keyword)
        position = GROUP_ARGUMENT_POSITION.get(name)
        if position is not None and position < len(positional):
            grouping_arguments.add(positional[position])
    identifiers = [
        item
        for item in IDENT_RE.findall(expression)
        if item not in calls
        and item not in RESERVED_WORDS
        and item not in keyword_names
        and item not in local_names
    ]
    unknown_fields = sorted({item for item in identifiers if item not in KNOWN_FIELDS and not item.startswith("ts_")})
    catalog = catalog or load_catalog()
    catalog_fields = {str(field.get("id")): field for field in catalog.get("fields", []) if field.get("id")}
    if unknown_fields and not catalog_fields:
        warnings.append("fields not in curated catalog: " + ", ".join(unknown_fields[:8]))
        codes.append("FIELD_NOT_FOUND")
    if catalog_fields:
        for identifier in sorted(set(identifiers)):
            field = catalog_fields.get(identifier)
            if field is None:
                errors.append(f"field is not present in the BRAIN field catalog: {identifier}")
                codes.append("FIELD_NOT_FOUND")
            elif not field.get("usable_matrix") and identifier not in grouping_arguments:
                errors.append(f"field is not a usable MATRIX input: {identifier}")
                codes.append("FIELD_UNSUPPORTED")

    for operator, arguments in parsed_calls:
        if not operator.startswith("ts_"):
            continue
        positional, keyword = _split_arguments(arguments)
        if not positional:
            errors.append(f"{operator} has no positional arguments")
            codes.append("SYNTAX_ERROR")
            continue
        unknown_keywords = sorted(set(keyword) - KEYWORD_ARGS.get(operator, frozenset()))
        if unknown_keywords:
            errors.append(f"{operator} does not accept keyword argument(s): {', '.join(unknown_keywords)}")
            codes.append("SYNTAX_ERROR")
        window = positional[-1]
        if re.fullmatch(r"-?\d+(?:\.\d+)?", window):
            value = float(window)
            if value <= 0:
                errors.append(f"{operator} window must be positive")
                codes.append("SYNTAX_ERROR")
            elif value < 1 or value > 2000:
                warnings.append(f"{operator} window {window} is unusual")
        else:
            warnings.append(f"{operator} window is not a literal and needs manual review")
        if operator == "ts_regression" and "rettype" in keyword:
            rettype = keyword["rettype"]
            if not re.fullmatch(r"\d+", rettype):
                errors.append(f"ts_regression rettype must be an integer literal, got {rettype}")
                codes.append("SYNTAX_ERROR")
            elif int(rettype) not in TS_REGRESSION_RETTYPES:
                errors.append(
                    f"ts_regression rettype {rettype} is out of range; valid values are "
                    f"{sorted(TS_REGRESSION_RETTYPES)}"
                )
                codes.append("SYNTAX_ERROR")
        if operator == "ts_decay_exp_window" and "factor" in keyword:
            factor = keyword["factor"]
            if re.fullmatch(r"-?\d+(?:\.\d+)?", factor) and not 0 < float(factor) < 1:
                errors.append(f"ts_decay_exp_window factor must satisfy 0 < factor < 1, got {factor}")
                codes.append("SYNTAX_ERROR")
        # A negative literal inside a ts_* call is a look-ahead risk. This is
        # scoped deliberately: trade_when(cond, alpha, -1) uses -1 as an exit
        # condition that is always false, which is the platform's own idiom.
        for argument in positional:
            if re.fullmatch(r"-\d+(?:\.\d+)?", argument):
                errors.append(f"{operator} has a negative numeric argument {argument}, which can introduce look-ahead")
                codes.append("SYNTAX_ERROR")
                break

    for operator, arguments in parsed_calls:
        if operator not in KNOWN_OPERATORS:
            continue
        positional, _keyword = _split_arguments(arguments)
        bounds = arity(operator)
        if bounds is None:
            continue
        minimum, maximum = bounds
        if len(positional) < minimum:
            errors.append(f"{operator} needs at least {minimum} positional argument(s), got {len(positional)}")
            codes.append("SYNTAX_ERROR")
        elif maximum is not None and len(positional) > maximum:
            errors.append(f"{operator} accepts at most {maximum} positional argument(s), got {len(positional)}")
            codes.append("SYNTAX_ERROR")

    if re.search(r"\bgroup_neutralize\s*\(", expression) and not re.search(
        r"\bgroup_neutralize\s*\([^,]+,\s*(bucket|[A-Za-z_][A-Za-z0-9_]*)", expression
    ):
        warnings.append("group_neutralize group argument needs manual review")
    if re.search(r"\bbucket\s*\(", expression) and "range=" not in expression and "buckets=" not in expression:
        warnings.append("bucket should specify an explicit range= or buckets=")
    if re.search(r"\bif_else\s*\(", expression) and not re.search(
        r"\bif_else\s*\(\s*[^,]*?(?:>|<|>=|<=|==|!=|is_nan|trade_when)", expression
    ):
        warnings.append("if_else condition is not a comparison; check it for NaN and look-ahead behaviour")

    complexity = _complexity(expression)
    if complexity["operators"] > 10:
        warnings.append(f"high operator count: {complexity['operators']}")
    if complexity["fields"] > 6:
        warnings.append(f"high field count: {complexity['fields']}")
    if complexity["max_depth"] > 7:
        warnings.append(f"deep nesting: {complexity['max_depth']}")

    expression_hash_value = expression_hash(expression)
    settings_hash_value = settings_hash(settings)
    key = trial_key(expression, settings)
    duplicate = None
    near_duplicate = None
    if registry:
        skeleton = expression_skeleton(expression)
        for alpha in registry.get("alphas", []):
            if not isinstance(alpha, dict):
                continue
            other_expression = str(alpha.get("expression") or "")
            if expression_hash(other_expression) == expression_hash_value:
                duplicate = alpha.get("id")
                break
            if expression_skeleton(other_expression) == skeleton:
                near_duplicate = alpha.get("id")
        if duplicate:
            if allow_existing:
                warnings.append(f"exact expression already exists as {duplicate}; using cached trial")
                codes.append("DUPLICATE_FAMILY")
            else:
                errors.append(f"exact expression already exists as {duplicate}")
                codes.append("DUPLICATE_FAMILY")
        elif near_duplicate:
            warnings.append(f"numeric-skeleton near duplicate of {near_duplicate}")
            codes.append("DUPLICATE_FAMILY")

    if "rank(" not in expression and "ts_rank(" not in expression and "zscore(" not in expression:
        warnings.append("expression has no explicit cross-sectional normalization")

    repair_actions: list[str] = []
    if "SYNTAX_ERROR" in codes:
        repair_actions.extend(["fix_expression_syntax", "rerun_verifier"])
    if "UNKNOWN_OPERATOR" in codes:
        repair_actions.extend(["check_operator_catalog", "replace_operator"])
    if "RESTRICTED_OPERATOR" in codes:
        repair_actions.extend(["replace_operator", "check_account_permission_level"])
    if "FIELD_NOT_FOUND" in codes:
        repair_actions.extend(["check_field_catalog", "replace_field"])
    if "DUPLICATE_FAMILY" in codes:
        repair_actions.extend(["change_data_field", "change_mechanism", "inspect_lineage"])
    if not repair_actions and warnings:
        repair_actions.append("manual_review")

    return {
        "passed": not errors,
        "errors": errors,
        "warnings": warnings,
        "codes": sorted(set(codes)),
        "repair_actions": sorted(set(repair_actions)),
        "expression_hash": expression_hash_value,
        "settings_hash": settings_hash_value,
        "trial_key": key,
        "complexity": complexity,
    }


def verify_candidates(
    candidates: list[dict[str, Any]],
    settings: dict[str, Any] | None = None,
    registry: dict[str, Any] | None = None,
    allow_existing: bool = False,
    catalog: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    results = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        report = verify_expression(
            str(candidate.get("expression") or ""),
            settings,
            registry,
            allow_existing=allow_existing,
            catalog=catalog,
        )
        results.append({**candidate, "verification": report})
    return results
