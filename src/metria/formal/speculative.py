"""Speculative decoding distribution-preservation contracts (#287, staged).

**Ideal algorithm** (one draft token, exact arithmetic). The draft proposes
``x ~ q``. It is accepted with probability ``min(1, p(x) / q(x))``. On
rejection, a token is resampled from the residual
``r = (p - q)+ / sum((p - q)+)``.

**Theorem.** For any categorical target ``p`` and draft ``q`` over the same
vocabulary, the output distribution is exactly ``p``. The accepted mass is
``min(p, q)(y)``, and the rejection mass is
``beta = 1 - sum(min(p, q)) = sum((p - q)+)``. So the output is
``min(p, q)(y) + beta * (p - q)+(y) / beta = p(y)``. When ``beta = 0`` (that
is, ``p == q``) rejection never happens, and the residual must not be formed.

What is checked here, with exact rationals:

* ``output_distribution`` computes the algorithm's output by enumerating its
  branches. It is a model of the procedure, not the closed form above.
* ``exhaustive`` compares it with ``p`` for **every** pair of distributions
  on a finite grid. Mutants must yield a concrete ``(p, q)`` witness.
* Processors (``top_k``, ``top_p``) define the target. Both the acceptance
  test and the residual must use the *processed* target.
* ``float64_distribution`` is the exact output distribution of an
  implementation that computes ``p / q`` in float64 and draws ``u`` on a
  2^-53 grid. Its deviation from ``p`` is reported, and kept apart from the
  ideal proof.
* ``two_token_distribution`` checks the multi-token extension for the first
  two emitted tokens. It assumes per-prefix conditional distributions and a
  continuation round from the emitted prefix. The induction relies on the
  one-step theorem. A stale-draft mutant must fail.

Out of scope: sampling features without an exact model (temperature on
logits, repetition penalties), batched or tree drafts, and any real engine.
An implementation claim needs separately verified correspondence;
``implementation_claim`` blocks without it.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections.abc import Iterator, Mapping, Sequence
from fractions import Fraction
from typing import Any

VERSION = "1"
CONTRACT_SCHEMA = "metria.speculative_contract.v1"
VARIANTS = (
    "correct",
    "ratio_inverted",  # accepts with min(1, q/p)
    "residual_from_target",  # resamples from p instead of the residual
    "residual_absolute",  # residual |p - q| instead of (p - q)+
    "residual_unprocessed",  # acceptance uses processed p, residual the raw p
    "no_zero_mass_guard",  # forms the residual even when p == q
)
Distribution = list[Fraction]


class SpeculativeError(ValueError):
    """A distribution or contract is malformed, or an implementation fails."""


def distribution(values: Sequence[Any], where: str = "distribution") -> Distribution:
    """Exact, non-negative probabilities that sum to exactly one."""

    exact = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, str, Fraction)):
            raise SpeculativeError(
                f"{where}[{index}] must be an exact number (int, str or Fraction)"
            )
        try:
            number = Fraction(value)
        except (ValueError, ZeroDivisionError):
            raise SpeculativeError(f"{where}[{index}] is not a number") from None
        if number < 0:
            raise SpeculativeError(f"{where}[{index}] is negative")
        exact.append(number)
    if len(exact) < 2:
        raise SpeculativeError(f"{where} needs at least two outcomes")
    if sum(exact) != 1:
        raise SpeculativeError(f"{where} sums to {sum(exact)}, not 1")
    return exact


def process(p: Distribution, processors: Sequence[Mapping[str, Any]]) -> Distribution:
    """Exact top-k / top-p truncation with renormalization (ties keep lower IDs)."""

    current = list(p)
    for processor in processors:
        order = sorted(range(len(current)), key=lambda i: (-current[i], i))
        if processor.get("kind") == "top_k":
            k = processor.get("k")
            if not isinstance(k, int) or k < 1:
                raise SpeculativeError("top_k needs k >= 1")
            keep = set(order[:k])
        elif processor.get("kind") == "top_p":
            threshold = Fraction(str(processor.get("p")))
            if not 0 < threshold <= 1:
                raise SpeculativeError("top_p needs 0 < p <= 1")
            keep, mass = set(), Fraction(0)
            for index in order:
                keep.add(index)
                mass += current[index]
                if mass >= threshold:
                    break
        else:
            raise SpeculativeError(
                f"processor {processor.get('kind')!r} has no exact model"
            )
        kept = sum(current[i] for i in keep)
        current = [
            current[i] / kept if i in keep else Fraction(0) for i in range(len(current))
        ]
    return current


def output_distribution(
    p: Distribution,
    q: Distribution,
    variant: str = "correct",
    raw_p: Distribution | None = None,
) -> Distribution:
    """The algorithm's exact output distribution, by enumerating its branches."""

    if variant not in VARIANTS:
        raise SpeculativeError(f"variant must be one of {', '.join(VARIANTS)}")
    if len(p) != len(q):
        raise SpeculativeError("target and draft must share the vocabulary")
    accepted = [Fraction(0)] * len(p)
    rejected = Fraction(0)
    for x, (px, qx) in enumerate(zip(p, q, strict=True)):
        if qx == 0:
            continue  # never drafted
        ratio = qx / px if variant == "ratio_inverted" and px else (px / qx)
        if variant == "ratio_inverted" and px == 0:
            ratio = Fraction(1)
        accept = min(Fraction(1), ratio)
        accepted[x] += qx * accept
        rejected += qx * (1 - accept)
    residual = _residual(p, q, variant, raw_p, rejected)
    return [a + rejected * r for a, r in zip(accepted, residual, strict=True)]


def _residual(
    p: Distribution,
    q: Distribution,
    variant: str,
    raw_p: Distribution | None,
    rejected: Fraction,
) -> Distribution:
    if variant == "residual_from_target":
        return list(p)
    source = raw_p if variant == "residual_unprocessed" and raw_p is not None else p
    if variant == "residual_absolute":
        weights = [abs(a - b) for a, b in zip(source, q, strict=True)]
    else:
        weights = [max(Fraction(0), a - b) for a, b in zip(source, q, strict=True)]
    total = sum(weights)
    if total == 0:
        if variant == "no_zero_mass_guard":
            raise SpeculativeError("residual normalization divides by zero (p == q)")
        if rejected:
            raise AssertionError(
                "rejection mass without residual mass"
            )  # pragma: no cover
        return [Fraction(0)] * len(p)
    return [w / total for w in weights]


def _grid(size: int, denominator: int) -> Iterator[Distribution]:
    for cuts in itertools.combinations_with_replacement(
        range(denominator + 1), size - 1
    ):
        edges = (0, *cuts, denominator)
        yield [Fraction(b - a, denominator) for a, b in itertools.pairwise(edges)]


def exhaustive(
    variant: str = "correct", size: int = 3, denominator: int = 6
) -> dict[str, Any]:
    """Every (p, q) pair on the grid of multiples of 1/denominator."""

    if not 2 <= size <= 5 or not 1 <= denominator <= 12:
        raise SpeculativeError("grid: 2-5 outcomes and denominators 1-12")
    grid = list(_grid(size, denominator))
    pairs = 0
    for p in grid:
        for q in grid:
            pairs += 1
            try:
                got = output_distribution(p, q, variant)
            except SpeculativeError as error:
                return _found(variant, size, denominator, pairs, p, q, None, str(error))
            if got != p:
                return _found(
                    variant,
                    size,
                    denominator,
                    pairs,
                    p,
                    q,
                    got,
                    "output differs from target",
                )
    return {
        "variant": variant,
        "grid": {
            "outcomes": size,
            "denominator": denominator,
            "distributions": len(grid),
        },
        "pairs_checked": pairs,
        "status": "holds",
        "witness": None,
    }


def _found(
    variant: str,
    size: int,
    denominator: int,
    pairs: int,
    p: Distribution,
    q: Distribution,
    got: Distribution | None,
    problem: str,
) -> dict[str, Any]:
    return {
        "variant": variant,
        "grid": {"outcomes": size, "denominator": denominator},
        "pairs_checked": pairs,
        "status": "violated",
        "witness": {
            "target": [str(v) for v in p],
            "draft": [str(v) for v in q],
            "output": None if got is None else [str(v) for v in got],
            "problem": problem,
        },
    }


def processed_witness(variant: str) -> dict[str, Any] | None:
    """Processor correspondence: output must equal the *processed* target."""

    raw = distribution(["1/2", "1/4", "1/4"])
    p = process(raw, [{"kind": "top_k", "k": 2}])
    q = distribution(["1/6", "1/6", "2/3"])
    got = output_distribution(p, q, variant, raw_p=raw)
    if got == p:
        return None
    return {
        "raw_target": [str(v) for v in raw],
        "processed_target": [str(v) for v in p],
        "draft": [str(v) for v in q],
        "output": [str(v) for v in got],
    }


def check(variant: str = "correct") -> dict[str, Any]:
    """The exhaustive grid plus the processor-correspondence fixture."""

    report = exhaustive(variant)
    processed = processed_witness(variant)
    report["processor_check"] = "holds" if processed is None else "violated"
    if report["status"] == "holds" and processed is not None:
        report["status"], report["witness"] = (
            "violated",
            {
                **processed,
                "problem": "output differs from the processed target",
            },
        )
    return report


# --- finite precision -----------------------------------------------------------------

_GRID = 1 << 53


def float64_distribution(p: Distribution, q: Distribution) -> Distribution:
    """Exact output of a float64 implementation with u uniform on k / 2^53.

    It accepts when ``u < fl(fl(p) / fl(q))``, so the acceptance probability
    is ``ceil(min(1, fl(ratio)) * 2^53) / 2^53``. The residual uses
    float64-rounded weights, normalized exactly.
    """

    accepted = [Fraction(0)] * len(p)
    rejected = Fraction(0)
    for x, (px, qx) in enumerate(zip(p, q, strict=True)):
        if qx == 0:
            continue
        ratio = Fraction(float(px) / float(qx))
        accept = Fraction(math.ceil(min(Fraction(1), ratio) * _GRID), _GRID)
        accepted[x] += qx * accept
        rejected += qx * (1 - accept)
    weights = [
        Fraction(max(0.0, float(a) - float(b))) for a, b in zip(p, q, strict=True)
    ]
    total = sum(weights)
    residual = [w / total for w in weights] if total else [Fraction(0)] * len(p)
    if rejected and not total:
        residual = list(p)  # a reachable fallback in float arithmetic
    return [a + rejected * r for a, r in zip(accepted, residual, strict=True)]


def total_variation(a: Sequence[Fraction], b: Sequence[Fraction]) -> Fraction:
    return sum((abs(x - y) for x, y in zip(a, b, strict=True)), Fraction(0)) / 2


def finite_precision_report() -> dict[str, Any]:
    """Exact deviation of the float64 implementation on representative pairs."""

    cases = {
        "thirds": (["1/3", "1/3", "1/3"], ["1/2", "1/4", "1/4"]),
        "tiny_target": (["1/1000000007", "1000000006/1000000007"], ["1/2", "1/2"]),
        "sevenths": (["1/7", "2/7", "4/7"], ["3/7", "3/7", "1/7"]),
    }
    rows = {}
    for name, (p_text, q_text) in cases.items():
        p, q = distribution(p_text), distribution(q_text)
        deviation = total_variation(float64_distribution(p, q), p)
        rows[name] = {
            "target": p_text,
            "draft": q_text,
            "total_variation": str(deviation),
            "total_variation_float": float(deviation),
            "exact": deviation == 0,
        }
    return rows


# --- two-token induction --------------------------------------------------------------------


def two_token_distribution(
    p1: Distribution,
    p2: Sequence[Distribution],
    q1: Distribution,
    q2: Sequence[Distribution],
    stale_draft: bool = False,
) -> list[list[Fraction]]:
    """Exact distribution of the first two emitted tokens (two draft tokens per round).

    The cases are: reject at position 1 (emit a residual token, then a
    continuation round from that prefix); accept position 1 and reject
    position 2 (emit ``x1`` and the residual of ``p2(.|x1)``); or accept both.
    The continuation round's first token is distributed as ``p2(.|y1)`` by the
    one-step theorem (the induction step). With ``stale_draft`` the second
    token after a rejection reuses the old draft's ``x2``, which is a bug.
    """

    size = len(p1)
    joint = [[Fraction(0)] * size for _ in range(size)]
    accept1 = [min(q1[x], p1[x]) for x in range(size)]
    beta1 = Fraction(1) - sum(accept1, Fraction(0))
    residual1 = _residual(p1, q1, "correct", None, beta1)
    for y1 in range(size):
        if not residual1[y1]:
            continue
        for y2 in range(size):
            if stale_draft:
                # BUG: the stale draft's second token (drafted after x1) is emitted.
                follow = sum(q1[x1] * q2[x1][y2] for x1 in range(size))
            else:
                follow = p2[y1][y2]
            joint[y1][y2] += beta1 * residual1[y1] * follow
    for x1 in range(size):
        if not accept1[x1]:
            continue
        second = output_distribution(p2[x1], q2[x1])
        for y2 in range(size):
            joint[x1][y2] += accept1[x1] * second[y2]
    return joint


def two_token_check(stale_draft: bool = False) -> dict[str, Any]:
    p1 = distribution(["1/2", "1/3", "1/6"])
    q1 = distribution(["1/6", "1/2", "1/3"])
    p2 = [
        distribution(v)
        for v in (["1/3", "1/3", "1/3"], ["1/2", "0", "1/2"], ["1", "0", "0"])
    ]
    q2 = [
        distribution(v)
        for v in (["1/2", "1/2", "0"], ["1/3", "1/3", "1/3"], ["0", "1/2", "1/2"])
    ]
    joint = two_token_distribution(p1, p2, q1, q2, stale_draft)
    target = [[p1[a] * p2[a][b] for b in range(3)] for a in range(3)]
    return {
        "stale_draft": stale_draft,
        "equal": joint == target,
        "output": [[str(v) for v in row] for row in joint],
        "target": [[str(v) for v in row] for row in target],
    }


# --- empirical agreement is not equality --------------------------------------------------


def empirical_agreement(
    counts: Sequence[int], p: Distribution, delta: str = "0.05"
) -> dict[str, Any]:
    """Approximate agreement from samples, with a Hoeffding/union bound.

    It reports the estimated total variation and an upper confidence bound.
    It never reports equality, and it does not need matching seeds.
    """

    n = sum(counts)
    if n <= 0 or len(counts) != len(p) or any(c < 0 for c in counts):
        raise SpeculativeError(
            "counts must be non-negative, match the vocabulary and be non-empty"
        )
    confidence = float(Fraction(delta))
    radius = math.sqrt(math.log(2 * len(p) / confidence) / (2 * n))
    estimate = total_variation([Fraction(c, n) for c in counts], p)
    return {
        "samples": n,
        "estimated_total_variation": float(estimate),
        "upper_bound": min(1.0, float(estimate) + len(p) * radius / 2),
        "confidence": 1 - confidence,
        "claim": "approximate agreement only; this is not a proof of distribution equality",
    }


def sample(p: Distribution, q: Distribution, n: int, seed: int) -> list[int]:
    """Run the ideal algorithm n times with a seeded RNG (for empirical checks)."""

    import random

    rng = random.Random(seed)
    counts = [0] * len(p)
    for _ in range(n):
        x = rng.choices(range(len(q)), weights=[float(v) for v in q])[0]
        if rng.random() < float(min(Fraction(1), p[x] / q[x])):
            counts[x] += 1
            continue
        residual = _residual(p, q, "correct", None, Fraction(1))
        counts[rng.choices(range(len(p)), weights=[float(v) for v in residual])[0]] += 1
    return counts


# --- contracts and formal documents -----------------------------------------------------


def implementation_claim(contract: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Whether an implementation-level claim is allowed (never without correspondence)."""

    if not isinstance(contract, Mapping) or contract.get("schema") != CONTRACT_SCHEMA:
        raise SpeculativeError(f"contract schema must be {CONTRACT_SCHEMA}")
    reasons = []
    if contract.get("algorithm") != "rejection_sampling_v1":
        reasons.append(f"algorithm {contract.get('algorithm')!r} has no proof")
    if contract.get("arithmetic") != "exact":
        reasons.append(
            f"{contract.get('arithmetic')} arithmetic is outside the ideal proof "
            "(see the finite-precision report)"
        )
    unsupported = [
        p.get("kind")
        for p in contract.get("processors", [])
        if p.get("kind") not in ("top_k", "top_p")
    ]
    if unsupported:
        reasons.append(f"processors without an exact model: {unsupported}")
    if contract.get("draft_tokens") not in (1, 2):
        reasons.append("only one- and two-token drafts are modelled")
    implementation = contract.get("implementation") or {}
    if implementation.get("correspondence") != "verified":
        reasons.append("engine correspondence is not verified")
    return not reasons, reasons


def documents(report: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Model-scope obligation and result for the ideal one-step algorithm."""

    from .contracts import (
        canonical_json,
        obligation_digest,
        validate_obligation,
        validate_result,
    )

    variant = report["variant"]
    duty = validate_obligation(
        {
            "schema": "metria.formal_obligation.v1",
            "obligation_id": f"speculative.target-preservation.{variant.replace('_', '-')}",
            "property_id": "speculative.target_preservation",
            "property_version": VERSION,
            "subject": {
                "scope": "model",
                "ref": f"metria.formal.speculative ({variant}), exact rationals",
            },
            "spec_sha256": hashlib.sha256((__doc__ or "").encode()).hexdigest(),
            "assumptions": [
                {
                    "id": "independent-uniforms",
                    "statement": "Acceptance draws are independent uniforms on [0, 1).",
                },
                {
                    "id": "same-vocabulary",
                    "statement": "Target and draft share one vocabulary.",
                },
                {
                    "id": "exact-arithmetic",
                    "statement": "Probabilities and ratios are exact.",
                },
            ],
            "domain": {
                "kind": "enumerated",
                "description": f"all distribution pairs on {report['grid']['outcomes']} outcomes "
                f"in multiples of 1/{report['grid']['denominator']}",
            },
        }
    )
    status = "PROVED" if report["status"] == "holds" else "COUNTEREXAMPLE"
    evidence = hashlib.sha256(canonical_json(report).encode()).hexdigest()
    result: dict[str, Any] = {
        "schema": "metria.formal_result.v1",
        "obligation_id": duty["obligation_id"],
        "obligation_sha256": obligation_digest(duty),
        "status": status,
        "strength": "exhaustive" if status == "PROVED" else "none",
        "scope": "model",
        "backend": {"name": "metria-exact-branch-enumeration", "version": VERSION},
        "trust": "trusted_solver",
        "evidence_sha256": evidence,
        "assumption_witness": {
            "status": "justified",
            "justification": "p = q = uniform satisfies every assumption.",
        },
    }
    if status == "COUNTEREXAMPLE":
        result["counterexample_sha256"] = hashlib.sha256(
            canonical_json(report["witness"]).encode()
        ).hexdigest()
    return duty, validate_result(result)
