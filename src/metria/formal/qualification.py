"""Formal-versus-empirical qualification suite (#290, staged).

A versioned, CPU-only catalog of scoped cases. Every case is run by three
methods against the same ground truth:

* **formal**: the case's exhaustive or certified check (#279, #281, #284,
  #286-#289);
* **empirical**: a seeded randomized check with a fixed budget, the way the
  same fault would be hunted by testing. Depending on the family this is
  random walks, property-based sampling or Monte Carlo sampling;
* **hybrid**: fail-closed. It blocks if either method blocks, is
  inconclusive if neither blocks but one is inconclusive, and passes
  otherwise.

**Scoring.** For a bug, a block is *detected* and a pass is *missed*. For a
correct change, a block is a *false block* and a pass is *correct*. An
inconclusive result is never counted as detected or proved.

**Provenance.** Every mutant is labelled ``synthetic_mutant``. A synthetic
mutation is never relabelled as an upstream bug. The historical-defect slot
records why no pinned upstream defect is reproduced (``HISTORICAL``).

Results describe this catalog only. They are not a general claim that one
method is superior.
"""

from __future__ import annotations

import functools
import random
from collections.abc import Callable, Iterator
from fractions import Fraction
from typing import Any

CATALOG_SCHEMA = "metria.formal_benchmark_catalog.v1"
RESULTS_SCHEMA = "metria.formal_benchmark_results.v1"
VERSION = "1"
SEED = 2026

HISTORICAL = [
    {
        "id": "historical-upstream-defect",
        "status": "unavailable",
        "reason": "No upstream engine defect with a pinned issue/commit pair, license and "
        "ground truth can be reproduced on this CPU-only qualification host: the relevant "
        "defects live in native vLLM or llama.cpp builds. The slot stays open; synthetic "
        "mutants below are never relabelled as upstream bugs.",
    }
]


# --- gate rule mutants (#279) --------------------------------------------------------


def _gate_rule(mutant: str) -> Callable[[Any], tuple[bool, list[str]]]:
    from . import gate_policy as gp

    def rule(facts: Any) -> tuple[bool, list[str]]:
        if mutant == "verification_skips_formal" and facts.mode == "verification":
            return facts.empirical_ok, []
        if mutant == "unknown_treated_satisfied":
            facts = gp.Facts(
                facts.empirical_ok,
                facts.policy_required,
                facts.policy_present,
                facts.mode,
                tuple(
                    "satisfied" if o == "not_satisfied" else o for o in facts.outcomes
                ),
            )
        if (
            mutant == "empty_policy_allowed"
            and facts.policy_present
            and not facts.outcomes
        ):
            return facts.empirical_ok, []
        return gp.decide(facts)

    return rule


def _gate_formal(mutant: str) -> tuple[str, int]:
    from . import gate_policy as gp

    result = gp.model_check(_gate_rule(mutant))
    return ("pass" if result["holds"] else "block"), result["states"]


def _gate_empirical(mutant: str, budget: int = 300) -> tuple[str, int]:
    """Property-based testing over typical release traffic."""

    from . import gate_policy as gp

    rng = random.Random(SEED)
    rule = _gate_rule(mutant)
    common = ("satisfied",) * 6 + ("missing", "not_satisfied", "receipt_invalid")
    for drawn in range(1, budget + 1):
        present = rng.random() < 0.9
        count = rng.randint(1, 3) if present else 0
        facts = gp.Facts(
            empirical_ok=rng.random() < 0.8,
            policy_required=rng.random() < 0.5,
            policy_present=present,
            mode="promotion" if rng.random() < 0.95 else "verification",
            outcomes=tuple(rng.choice(common) for _ in range(count)),
        )
        if rule(facts)[0] != gp.specification(facts):
            return "block", drawn
    return "pass", budget


# --- state machines (#281, #288, #289): random walks ----------------------------------


@functools.cache
def _model_formal(family: str, variant: str, max_states: int) -> tuple[str, int]:
    module, bounds = _model(family, max_states)
    report = module.check(variant, bounds)
    status = {"holds": "pass", "violated": "block"}.get(
        report["status"], "inconclusive"
    )
    return status, report["states"]


def _model(family: str, max_states: int) -> tuple[Any, Any]:
    from . import distributed_model, kv_model, scheduler_model

    module = {
        "cache": kv_model,
        "scheduler": scheduler_model,
        "distributed": distributed_model,
    }[family]
    return module, module.Bounds(max_states=max_states)


def _violated(family: str, module: Any, state: Any, variant: str, bounds: Any) -> bool:
    if family == "cache":
        return bool(module.violations(state, variant))
    if family == "scheduler":
        return bool(module._problems(state, variant, bounds))
    return bool(module.violations(state))  # safety only: liveness is not sampled


def _walk_empirical(
    family: str, variant: str, walks: int = 200, depth: int = 12
) -> tuple[str, int]:
    module, bounds = _model(family, 10)
    rng = random.Random(SEED)
    steps = 0
    for _ in range(walks):
        state = module.initial(bounds)
        for _ in range(depth):
            if _violated(family, module, state, variant, bounds):
                return "block", steps
            options = list(module.successors(state, variant, bounds))
            if not options:
                break
            state = rng.choice(options)[1]
            steps += 1
        if _violated(family, module, state, variant, bounds):
            return "block", steps
    return "pass", steps


# --- numerics (#284) and speculative decoding (#287) ----------------------------------


def _numeric_formal(variant: str) -> tuple[str, int]:
    from . import numeric

    problems = numeric.check_certificate(numeric.certificate())
    if problems:
        return "inconclusive", 0
    return ("pass" if numeric.witness(variant) is None else "block"), 126


def _numeric_empirical(variant: str, budget: int = 2000) -> tuple[str, int]:
    """Random finite in-domain inputs (as a fuzzer would draw them)."""

    from . import numeric

    rng = random.Random(SEED)
    values = [x for x in numeric._float16_values() if x == x and abs(x) <= 448]
    for drawn in range(1, budget + 1):
        x = rng.choice(values)
        error = numeric.error(x, 1, variant)
        if error is None or error > numeric.bound(Fraction(x)):
            return "block", drawn
    return "pass", budget


def _speculative_formal(variant: str) -> tuple[str, int]:
    from . import speculative

    report = speculative.check(variant)
    return ("pass" if report["status"] == "holds" else "block"), report["pairs_checked"]


def _speculative_empirical(
    variant: str, pairs: int = 5, samples: int = 20_000
) -> tuple[str, int]:
    """Monte Carlo on random target/draft pairs; a confidence test, not a proof."""

    from . import speculative

    rng = random.Random(SEED)
    grid = list(speculative._grid(3, 6))
    drawn = 0
    for _ in range(pairs):
        p, q = rng.choice(grid), rng.choice(grid)
        try:
            output = speculative.output_distribution(p, q, variant)
        except speculative.SpeculativeError:
            return "block", drawn  # the implementation crashed on this input
        counts = [0] * len(p)
        for index in rng.choices(
            range(len(p)), weights=[float(v) for v in output], k=samples
        ):
            counts[index] += 1
        drawn += samples
        report = speculative.empirical_agreement(counts, p)
        radius = report["upper_bound"] - report["estimated_total_variation"]
        if report["estimated_total_variation"] > radius:
            return "block", drawn
    return "pass", drawn


# --- the catalog -------------------------------------------------------------------------


def _case(
    case_id: str, family: str, kind: str, truth: str, variant: str, note: str
) -> dict[str, Any]:
    return {
        "id": case_id,
        "family": family,
        "kind": kind,
        "ground_truth": truth,
        "variant": variant,
        "provenance": "Metria-authored synthetic case"
        if kind != "valid_change"
        else "reference implementation",
        "note": note,
    }


_MUTANTS = {
    "cache": (
        ("broken_refcount", "premature_eviction", "stale_reuse", "incompatible_prefix"),
        "#281 lifecycle fault",
    ),
    "scheduler": (
        (
            "duplicate_completion",
            "cancel_race",
            "token_misassociation",
            "resource_leak",
            "use_after_free",
        ),
        "#288 lifecycle fault",
    ),
    "distributed": (
        ("free_on_send", "stale_epoch_accepted", "request_id_ignored", "no_resend"),
        "#289 protocol fault",
    ),
    "numerical": (
        ("truncate", "fnuz_max", "flush_subnormals", "inf_saturates"),
        "#284 rounding/saturation fault",
    ),
    "speculative": (
        (
            "ratio_inverted",
            "residual_absolute",
            "residual_unprocessed",
            "no_zero_mass_guard",
        ),
        "#287 acceptance/residual fault",
    ),
}
_PREFIX = {"numerical": "numeric"}
_GATE_MUTANTS = (
    (
        "gate-verification-bypass",
        "verification_skips_formal",
        "verification mode skips formal requirements",
    ),
    (
        "gate-unknown-as-satisfied",
        "unknown_treated_satisfied",
        "not_satisfied results counted as satisfied",
    ),
    (
        "gate-empty-policy",
        "empty_policy_allowed",
        "a policy with no obligations passes",
    ),
)
_VALID = (
    ("gate-correct", "gate", "valid_change", "the shipped gate rule"),
    ("cache-correct", "cache", "valid_change", "#281 correct model"),
    ("scheduler-correct", "scheduler", "valid_change", "#288 correct model"),
    ("distributed-correct", "distributed", "valid_change", "#289 correct protocol"),
    ("numeric-correct", "numerical", "valid_change", "#284 E4M3 reference"),
    (
        "speculative-aa",
        "speculative",
        "aa_control",
        "the exact algorithm against its own target",
    ),
)


def catalog() -> list[dict[str, Any]]:
    rows = [
        _case(i, family, kind, "no_bug", "correct", note)
        for i, family, kind, note in _VALID
    ]
    rows += [
        _case(i, "gate", "synthetic_mutant", "bug", v, note)
        for i, v, note in _GATE_MUTANTS
    ]
    for family, (variants, note) in _MUTANTS.items():
        prefix = _PREFIX.get(family, family)
        rows += [
            _case(f"{prefix}-{v}", family, "synthetic_mutant", "bug", v, note)
            for v in variants
        ]
    rows.append(
        _case(
            "cache-state-limit",
            "cache",
            "resource_limit",
            "no_bug",
            "correct",
            "exploration capped at 200 states",
        )
    )
    rows.append(
        _case(
            "kernel-unsupported-claim",
            "kernel",
            "unsupported",
            "unknown",
            "memory_safety",
            "a claim no backend can check",
        )
    )
    return rows


def _run(case: dict[str, Any]) -> tuple[tuple[str, int], tuple[str, int]]:
    family, variant = case["family"], case["variant"]
    if case["kind"] == "resource_limit":
        return _model_formal(family, variant, 200), _walk_empirical(family, variant)
    if family == "gate":
        return _gate_formal(variant), _gate_empirical(variant)
    if family in ("cache", "scheduler", "distributed"):
        return _model_formal(family, variant, 2_000_000), _walk_empirical(
            family, variant
        )
    if family == "numerical":
        return _numeric_formal(variant), _numeric_empirical(variant)
    if family == "speculative":
        return _speculative_formal(variant), _speculative_empirical(variant)
    return _kernel_unsupported(), ("inconclusive", 0)


def _kernel_unsupported() -> tuple[str, int]:
    from . import kernels

    contract = kernels._contract("unsupported", ["int8", "int4"], [1, 16])
    contract["claim"] = "memory_safety"
    record = kernels.check_reduction(
        contract, {"tile": 1, "partial_bits": 16, "partial_mode": "wrap"}
    )
    return ("inconclusive" if record["status"] == "UNSUPPORTED" else "block"), 0


def _hybrid(formal: str, empirical: str) -> str:
    if "block" in (formal, empirical):
        return "block"
    return "inconclusive" if "inconclusive" in (formal, empirical) else "pass"


def _score(truth: str, decision: str) -> str:
    if decision == "inconclusive":
        return "inconclusive"
    if truth == "bug":
        return "detected" if decision == "block" else "missed"
    if truth == "no_bug":
        return "false_block" if decision == "block" else "correct_pass"
    return "unscored"


def _rows() -> Iterator[dict[str, Any]]:
    for case in catalog():
        (formal, formal_work), (empirical, empirical_work) = _run(case)
        decisions = {
            "formal": formal,
            "empirical": empirical,
            "hybrid": _hybrid(formal, empirical),
        }
        yield {
            "case": case["id"],
            "family": case["family"],
            "kind": case["kind"],
            "ground_truth": case["ground_truth"],
            "decisions": decisions,
            "scores": {
                m: _score(case["ground_truth"], d) for m, d in decisions.items()
            },
            "work": {"formal": formal_work, "empirical": empirical_work},
        }


def run() -> dict[str, Any]:
    """Run every case; deterministic (no wall-clock data in the result)."""

    rows = list(_rows())
    summary: dict[str, Any] = {}
    for method in ("formal", "empirical", "hybrid"):
        tally: dict[str, int] = {}
        by_family: dict[str, dict[str, int]] = {}
        for row in rows:
            score = row["scores"][method]
            tally[score] = tally.get(score, 0) + 1
            family = by_family.setdefault(row["family"], {})
            family[score] = family.get(score, 0) + 1
        bugs = sum(1 for row in rows if row["ground_truth"] == "bug")
        summary[method] = {
            "counts": dict(sorted(tally.items())),
            "detected_of_bugs": f"{tally.get('detected', 0)}/{bugs}",
            "by_family": {
                k: dict(sorted(v.items())) for k, v in sorted(by_family.items())
            },
        }
    return {
        "schema": RESULTS_SCHEMA,
        "version": VERSION,
        "seed": SEED,
        "budgets": {
            "gate_samples": 300,
            "random_walks": "200 walks x 12 steps",
            "numeric_samples": 2000,
            "speculative": "5 random pairs x 20000 samples",
        },
        "cases": rows,
        "summary": summary,
        "historical": HISTORICAL,
        "limitations": [
            "All bugs are synthetic mutants authored with the checks; detection rates "
            "describe this catalog, not real-world defect populations.",
            "Empirical budgets are fixed and modest; larger budgets would find more.",
            "Formal results are model-scope; none qualifies a native engine.",
            "Inconclusive results are never counted as detected or proved.",
        ],
    }


def export_catalog() -> dict[str, Any]:
    return {
        "schema": CATALOG_SCHEMA,
        "version": VERSION,
        "cases": catalog(),
        "historical": HISTORICAL,
    }
