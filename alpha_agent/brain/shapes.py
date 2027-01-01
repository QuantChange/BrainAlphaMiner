"""Shape proposals: the one job left to the language model.

Every family found so far came from a *shape*, not a field. Swapping
``returns`` for ``close/vwap`` for a customer-return sign left the factor
unchanged at 0.63-0.96 correlation, while changing the skeleton produced two
independent families. A parameter sweep cannot make that move, so this is where
the model is asked to contribute.

The model is deliberately not allowed to choose fields. It returns a skeleton
with a single ``{signal}`` placeholder; the planner picks the field, and the
skeleton is validated against the operator catalog and the saturated signatures
before anything is simulated.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from alpha_agent.brain import structure
from alpha_agent.brain.fields import load_catalog
from alpha_agent.brain.verifier import verify_expression

PLACEHOLDER = "{signal}"

# The shape the planner already explores exhaustively. A proposal that reduces
# to this is not new work.
CANONICAL_SHAPE = "group_neutralize(rank(-ts_rank({signal}, 250)), subindustry)"

SHAPE_SYSTEM_PROMPT = """
You propose alpha *shape skeletons* for WorldQuant BRAIN, not finished alphas.

A skeleton is a BRAIN Fast Expression template containing at least one
`{signal}` placeholder where the data field goes. The field is chosen later by
a deterministic planner, so never write a field name where `{signal}` belongs.
Any second field you need must be a fixed, real catalog field, because the
planner cannot pick a sensible pair.

## What counts as success

A shape is judged by whether the resulting alpha passes all eight platform
checks. Across 1167 simulated alphas the failures break down like this:

- LOW_SUB_UNIVERSE_SHARPE — the most common failure, 45-51% of alphas. The
  check compares the alpha's Sharpe on the largest-cap subset against a limit
  derived from its overall Sharpe. A shape whose signal lives only in small
  caps fails here even with a high headline Sharpe.
- LOW_FITNESS — the second most common. Fitness is
  `sharpe * sqrt(abs(returns) / max(turnover, 0.125))`, so a shape that trades
  slowly earns few returns and caps out regardless of Sharpe.
- CONCENTRATED_WEIGHT — 8-12% of alphas. Weights pile onto a handful of
  instruments.

So the target is not "a high Sharpe". It is a Sharpe that survives on large
caps, with enough turnover to earn returns, spread across many instruments.

## What has actually worked

Of the 15 submitted alphas, 87% pass the signal through `ts_rank` and most wrap
that in a cross-sectional `rank` before any combination. When two terms are
combined, the combination is a sum of separately ranked terms, not a product.
The recurring patterns are:

    group_neutralize(rank(-ts_rank({signal}, N)), subindustry)
    group_neutralize(rank(-ts_rank(if_else(is_nan({signal}), 0, {signal}), N)), subindustry)
    group_neutralize(rank(-ts_rank(ts_mean({signal}, M), N)), subindustry)
    rank(ts_rank(A, N)) + rank(ts_rank(B, N))

Measured over the whole registry, shapes containing a product or quotient
actually pass slightly more often (10.9% vs 6.0%), so avoid them for their own
sake is not the lesson. The lesson is that the outer `rank` and the inner
`ts_rank` are what spread the signal across the cross-section, and removing
them is what causes concentration and sub-universe failures.

## Constraints, all enforced by a verifier after you answer

- Use only operators the account can call. These are NOT callable and fail
  immediately: regression_neut, vector_neut, ts_returns, ts_skewness,
  ts_kurtosis, ts_decay_exp_window, clamp, truncate, keep, tanh, fraction.
- `hump` takes exactly one positional argument and its threshold must be the
  `hump=` keyword.
- No Python syntax, no assignment, no future data.

## How complex a skeleton may be

Simple skeletons are not the whole answer. Across 1319 simulated alphas nothing
has ever been tried above eight operators, and the space between six and eight
holds twelve alphas in total. The measurable evidence does not punish
complexity: among single-statement alphas, six operators show a median
out-of-sample Sharpe of 1.33 against 0.26 for one to three, and four operators
are independent of the submitted pool 72.9% of the time against 55.1% for one
to three.

So propose a range: up to 6 time-series operators and up to 4 fields besides
`{signal}`. Include both short skeletons and long ones in the same batch — a
batch of only simple shapes wastes the unexplored space, and a batch of only
elaborate ones loses the cheap wins.

Prefer complexity that earns its place. A second field should be there because
it removes something from the first, not because it adds a correlated signal:
combining two legs of the same family raises correlation with the pool rather
than lowering it.

## Measured dead ends, do not re-propose these

- Neutralisation grouping and lookback window do not decorrelate. Both were
  swept and stayed above 0.93 against the submitted pool.
- Adding a fourth leg can raise correlation rather than lower it.
- `hump` on a ranked signal is inert: every threshold from 0.01 to 0.5 gave
  identical results.

## One thing you cannot fix

A shape cannot rescue a weak field. In five controlled experiments the
canonical shape on the chosen field scored between 0.36 and 0.89 Sharpe, and
every alternative shape landed in the same range. Propose shapes that give a
mediocre field a genuine second chance, not shapes that assume a strong one.

Return JSON only.
"""

SHAPE_USER_PROMPT = """
Propose {n} shape skeletons.

The shape already explored exhaustively, do not propose it or a near-clone:
{canonical}

Saturated structural signatures, avoid these:
{saturated}

Distilled rules from completed sweeps:
{rules}

For each skeleton return:
- skeleton: the template, containing at least one `{{signal}}`
- mechanism: what the shape isolates, in one sentence
- how_it_spreads: why the weights will not concentrate on a few instruments
- large_cap_behaviour: why the signal survives on the largest-cap subset
- expected_speed: "fast", "medium" or "slow", with the reason
- complexity: "simple" for up to 4 operators, "complex" for more

Do not propose a skeleton merely because it is different. A shape earns its
simulation by having a reason to spread across the cross-section and to
survive on large caps.

Return:
{{"shapes": [{{"skeleton": "...", "mechanism": "...", "how_it_spreads": "...",
"large_cap_behaviour": "...", "expected_speed": "...", "complexity": "..."}}]}}
"""


@dataclass
class ShapeProposal:
    skeleton: str
    mechanism: str = ""
    why_new: str = ""
    how_it_spreads: str = ""
    large_cap_behaviour: str = ""
    expected_speed: str = ""
    complexity: str = ""
    rejected: str = ""
    signature: str = ""
    signature_independence: float | None = None
    relaxed: str = ""
    operators: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "skeleton": self.skeleton,
            "mechanism": self.mechanism,
            "why_new": self.why_new,
            "how_it_spreads": self.how_it_spreads,
            "large_cap_behaviour": self.large_cap_behaviour,
            "expected_speed": self.expected_speed,
            "complexity": self.complexity,
            "rejected": self.rejected,
            "signature": self.signature,
            "signature_independence": self.signature_independence,
            "relaxed": self.relaxed,
            "operators": self.operators,
        }


def _extract_json(content: str) -> dict[str, Any]:
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")
        if start < 0 or end <= start:
            raise
        payload = json.loads(content[start : end + 1])
    if not isinstance(payload, dict):
        raise ValueError("model response must be a JSON object")
    return payload


def _probe_field(catalog: dict[str, Any]) -> str | None:
    """A high-coverage field used only to check a skeleton is well formed."""
    best: tuple[float, str] | None = None
    for entry in catalog.get("fields", []):
        if not isinstance(entry, dict) or not entry.get("usable_matrix"):
            continue
        try:
            coverage = float(entry.get("coverage") or 0.0)
        except (TypeError, ValueError):
            continue
        if coverage < 0.95:
            continue
        name = str(entry["id"])
        if best is None or coverage > best[0]:
            best = (coverage, name)
    return best[1] if best else None


def shape_signature(analysis: dict[str, Any]) -> str:
    """Structural signature without the field tags.

    Tags depend on which field fills the placeholder, so a skeleton is compared
    on the part of the signature that is actually a property of the shape.
    """
    groupings = ",".join(analysis.get("known_groupings") or []) or "none"
    transforms = ",".join(analysis.get("transform_classes") or []) or "none"
    return (
        f"group={groupings}"
        f"|nanfill={int(bool(analysis.get('nan_fill')))}"
        f"|multi={int(bool(analysis.get('multi_statement')))}"
        f"|xf={transforms}"
    )


def _submitted_signatures(registry: dict[str, Any], catalog: dict[str, Any]) -> set[str]:
    signatures: set[str] = set()
    for alpha in registry.get("alphas", []):
        if not isinstance(alpha, dict):
            continue
        if str(alpha.get("status") or "").upper() != "ACTIVE":
            continue
        expression = str(alpha.get("expression") or "")
        if not expression:
            continue
        signatures.add(shape_signature(structure.analyze_structure(expression, catalog)))
    return signatures


# Proposing a shape means reasoning about why its weights will spread and why it
# survives on large caps, so the model thinks before answering. Temperature is
# kept moderate: at 0.8 the same prompt produced between two and six accepted
# skeletons across runs, which makes a result hard to reproduce.
SHAPE_TEMPERATURE = 0.5
SHAPE_REASONING_EFFORT = "high"
# Reasoning tokens count toward max_tokens. A measured call spent 5576 tokens
# reasoning and 740 on the answer, so a ceiling of 8000 leaves almost no room
# when the model reasons longer and truncates the JSON mid-string.
SHAPE_MAX_TOKENS = 16000

# A structural signature is only a proxy for "will this correlate with the
# pool". Measured on the registry it is a poor one for single-statement shapes:
# the busiest saturated signature has a median within-group correlation of 0.24
# and 94% of its pairs are independent, while multi-statement signatures sit at
# 0.98 with under 15% independent. Rejecting a proposal on signature alone
# therefore blocks a large region that is demonstrably diverse.
SIGNATURE_SAMPLE = 25
DIVERSE_SIGNATURE_THRESHOLD = 0.5

_SIGNATURE_CACHE: dict[tuple[int, str], dict[str, float]] = {}


def signature_independence(
    registry: dict[str, Any],
    series: dict[str, dict[str, float]],
    catalog: dict[str, Any],
    sample: int = SIGNATURE_SAMPLE,
) -> dict[str, float]:
    """Fraction of within-signature pairs that are independent of each other.

    Sampled rather than exhaustive: the busiest signature holds hundreds of
    alphas, and an exhaustive pairwise pass would be millions of correlations.
    """
    import itertools
    import random

    from alpha_agent.brain.correlate import pearson

    key = (len(registry.get("alphas", [])), str(sample))
    cached = _SIGNATURE_CACHE.get(key)
    if cached is not None:
        return cached

    groups: dict[str, list[str]] = {}
    for alpha in registry.get("alphas", []):
        if not isinstance(alpha, dict):
            continue
        expression = str(alpha.get("expression") or "")
        alpha_id = str(alpha.get("id") or "")
        if not expression or alpha_id not in series:
            continue
        signature = shape_signature(structure.analyze_structure(expression, catalog))
        groups.setdefault(signature, []).append(alpha_id)

    random.seed(0)
    result: dict[str, float] = {}
    for signature, ids in groups.items():
        if len(ids) < 4:
            continue
        chosen = ids if len(ids) <= sample else random.sample(ids, sample)
        correlations = [
            abs(value)
            for left, right in itertools.combinations(chosen, 2)
            for value in [pearson(series[left], series[right])]
            if value is not None
        ]
        if not correlations:
            continue
        result[signature] = sum(1 for c in correlations if c <= 0.70) / len(correlations)

    _SIGNATURE_CACHE[key] = result
    return result


def validate_shape(
    skeleton: str,
    catalog: dict[str, Any],
    saturated: set[str],
    submitted: set[str],
    independence: dict[str, float] | None = None,
) -> ShapeProposal:
    """Check a skeleton before it is allowed to cost a simulation."""
    proposal = ShapeProposal(skeleton=skeleton)
    count = skeleton.count(PLACEHOLDER)
    if count < 1:
        proposal.rejected = f"contains no {PLACEHOLDER}, so the planner cannot place a field"
        return proposal
    # More than one occurrence is fine and common: a conditional shape has to
    # reference the signal on both sides of the test. Every occurrence is
    # filled with the same field, so there is no ambiguity.
    other = re.findall(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}", skeleton)
    unknown = sorted({name for name in other if name != "signal"})
    if unknown:
        proposal.rejected = f"unknown placeholder(s): {', '.join(unknown)}"
        return proposal
    if skeleton.strip() == CANONICAL_SHAPE:
        proposal.rejected = "identical to the canonical shape the planner already sweeps"
        return proposal

    probe = _probe_field(catalog)
    if probe is None:
        proposal.rejected = "no high-coverage field available to validate against"
        return proposal
    expression = skeleton.replace(PLACEHOLDER, probe)
    report = verify_expression(expression)
    if not report.get("passed"):
        proposal.rejected = "; ".join(report.get("errors", []))[:240] or "verifier rejected it"
        return proposal

    analysis = structure.analyze_structure(expression, catalog)
    proposal.signature = shape_signature(analysis)
    proposal.operators = sorted(analysis.get("operators") or [])
    # A signature is only a proxy for "this will correlate with the pool", and a
    # weak one: the busiest signature occupied by a submitted alpha has 80% of
    # its within-signature pairs independent. Where the measured independence is
    # high, sharing a signature is not evidence of correlation, so the proposal
    # is allowed through and the rate is recorded for audit.
    rate = (independence or {}).get(proposal.signature)
    diverse = rate is not None and rate > DIVERSE_SIGNATURE_THRESHOLD
    if proposal.signature in submitted:
        if not diverse:
            proposal.rejected = f"signature {proposal.signature} is already in the submitted pool"
            return proposal
        proposal.signature_independence = round(rate, 4)
        proposal.relaxed = "submitted"
    elif proposal.signature in saturated:
        if not diverse:
            proposal.rejected = f"signature {proposal.signature} is already saturated"
            return proposal
        proposal.signature_independence = round(rate, 4)
        proposal.relaxed = "saturated"
    return proposal


def propose_shapes(
    client: Any,
    n_shapes: int = 6,
    saturated_signatures: list[str] | None = None,
    distilled_rules: list[dict[str, Any]] | None = None,
    registry: dict[str, Any] | None = None,
    catalog: dict[str, Any] | None = None,
    series: dict[str, dict[str, float]] | None = None,
) -> tuple[list[ShapeProposal], dict[str, Any]]:
    """Ask the model for skeletons, then keep only the ones that survive validation."""
    catalog = catalog or load_catalog()
    registry = registry or {}
    saturated = {shape_signature_of(item) for item in (saturated_signatures or [])}
    submitted = _submitted_signatures(registry, catalog)
    independence: dict[str, float] = {}
    if series:
        independence = signature_independence(registry, series, catalog)
    rules = "\n".join(
        f"- {rule.get('statement', '').strip()}" for rule in (distilled_rules or [])
    ) or "- none recorded yet"

    user_prompt = SHAPE_USER_PROMPT.format(
        n=n_shapes,
        canonical=CANONICAL_SHAPE,
        saturated="\n".join(sorted(saturated)) or "- none",
        rules=rules,
    )
    # Reasoning tokens count toward max_tokens, so a thinking call needs a much
    # larger ceiling than the JSON alone would: at 2400 the model can spend the
    # whole budget reasoning and truncate the answer.
    content, usage = client.chat(
        [
            {"role": "system", "content": SHAPE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=SHAPE_TEMPERATURE,
        max_tokens=SHAPE_MAX_TOKENS,
        json_mode=True,
        thinking=True,
        reasoning_effort=SHAPE_REASONING_EFFORT,
    )
    payload = _extract_json(content)
    raw = payload.get("shapes")
    if not isinstance(raw, list):
        raise ValueError("model response must contain a shapes list")

    accepted: list[ShapeProposal] = []
    rejected: list[ShapeProposal] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        skeleton = str(item.get("skeleton") or "").strip()
        if not skeleton or skeleton in seen:
            continue
        seen.add(skeleton)
        proposal = validate_shape(skeleton, catalog, saturated, submitted, independence)
        proposal.mechanism = str(item.get("mechanism") or "").strip()
        proposal.why_new = str(item.get("why_new") or "").strip()
        proposal.how_it_spreads = str(item.get("how_it_spreads") or "").strip()
        proposal.large_cap_behaviour = str(item.get("large_cap_behaviour") or "").strip()
        proposal.expected_speed = str(item.get("expected_speed") or "").strip()
        proposal.complexity = str(item.get("complexity") or "").strip()
        (rejected if proposal.rejected else accepted).append(proposal)

    summary = {
        "n_requested": n_shapes,
        "n_returned": len(raw),
        "n_accepted": len(accepted),
        "n_rejected": len(rejected),
        "n_diverse_signatures": sum(
            1 for rate in independence.values() if rate > DIVERSE_SIGNATURE_THRESHOLD
        ),
        "usage": usage.__dict__ if hasattr(usage, "__dict__") else str(usage),
    }
    return accepted, {"summary": summary, "rejected": [item.to_dict() for item in rejected]}


def shape_signature_of(signature: str) -> str:
    """Strip the field-tag segment from a success-memory signature.

    Success memory records ``group=..|nanfill=..|multi=..|xf=..|tags=..``; the
    tag segment depends on the field, so it cannot take part in comparing a
    skeleton whose field is not chosen yet.
    """
    parts = [segment for segment in str(signature).split("|") if not segment.startswith("tags=")]
    return "|".join(parts)


def materialize(skeleton: str, signal: str) -> str:
    return skeleton.replace(PLACEHOLDER, signal)
