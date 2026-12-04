"""Fixed-context greedy token stability certificates (#285, staged).

Given the *reference* logits for a pinned token context and a **sound**
bound on how far the candidate's logits can be from them, decide whether
greedy decoding must pick the same next token.

* **Uniform bound** ``|candidate_i - reference_i| <= epsilon`` for every
  token: the next token is certified when ``r_top - r_j > 2 epsilon`` for
  every competitor ``j``. With ties broken to the lowest token ID, equality
  ``r_top - r_j == 2 epsilon`` is still safe only when ``j > top``.
* **Per-logit intervals** ``lower_i <= candidate_i <= upper_i`` on the
  candidate's own logits (they need not contain the reference): token ``t``
  is certified when ``lower_t > upper_j`` for every ``j``, or equality with
  ``t < j``. If the certified token differs from the reference token, that
  is a *proven* change. Intervals derived from ``|c - r| <= d`` contain the
  reference, so they can prove stability but never a change.

Only sound bounds count. They must cover **every** logit in the vocabulary
and be declared sound by their provenance. A top-k-only capture, an observed
or sampled difference, a missing logit or an unsupported logit processor
makes the context ``unavailable``, never certified. A context whose bound is
too loose is ``uncertified``, which is never reported as a token change.

Trajectories are certified by induction only when every step is certified
stable, each context extends the previous one by the certified token, and
decoding terminates (EOS or ``max_new_tokens``) under the same deterministic
greedy contract. Sampled decoding is out of scope.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from typing import Any

from . import numeric

CONTRACT_SCHEMA = "metria.greedy_contract.v1"
CERTIFICATE_SCHEMA = "metria.greedy_certificate.v1"
VERSION = "1"
OUTCOMES = ("stable", "certified_change", "uncertified", "unavailable")
_PROCESSORS = ("mask", "temperature")


class GreedyError(ValueError):
    """A contract, logit vector or bound is malformed."""


def _number(value: Any, where: str) -> Fraction | None:
    """An exact logit; ``None`` is negative infinity (a token that cannot win)."""

    if isinstance(value, str):
        if value.strip() == "-inf":
            return None
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError):
            raise GreedyError(f"{where} is not a number") from None
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GreedyError(f"{where} is not a number")
    if isinstance(value, float):
        if math.isnan(value) or value == math.inf:
            raise GreedyError(f"{where} must not be NaN or +inf")
        if value == -math.inf:
            return None
    return Fraction(value)


def validate_contract(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping) or value.get("schema") != CONTRACT_SCHEMA:
        raise GreedyError(f"contract schema must be {CONTRACT_SCHEMA}")
    expected = {
        "schema",
        "vocab_size",
        "vocab_sha256",
        "decoding",
        "tie_break",
        "processors",
        "eos_token",
        "max_new_tokens",
    }
    if set(value) != expected:
        raise GreedyError("contract fields are missing or unknown")
    size = value["vocab_size"]
    if isinstance(size, bool) or not isinstance(size, int) or size < 2:
        raise GreedyError("vocab_size must be an integer of at least 2")
    eos, limit = value["eos_token"], value["max_new_tokens"]
    if isinstance(eos, bool) or not isinstance(eos, int) or not 0 <= eos < size:
        raise GreedyError("eos_token must be a token ID")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise GreedyError("max_new_tokens must be a positive integer")
    if not isinstance(value["processors"], list):
        raise GreedyError("processors must be a list")
    return dict(value)


def _support(contract: Mapping[str, Any]) -> str | None:
    """Why the contract is outside the certified scope, if it is."""

    if contract["decoding"] != "greedy":
        return f"{contract['decoding']} decoding is outside the certified scope"
    if contract["tie_break"] != "lowest_index":
        return f"tie-break {contract['tie_break']!r} is not supported"
    for processor in contract["processors"]:
        kind = processor.get("kind") if isinstance(processor, Mapping) else None
        if kind not in _PROCESSORS:
            return f"logit processor {kind!r} is not supported"
    return None


def _processed(
    contract: Mapping[str, Any], logits: Sequence[Fraction | None], epsilon_scale: bool
) -> tuple[list[Fraction | None], Fraction]:
    """Apply masks and temperature; returns logits and the bound's scale factor."""

    values = list(logits)
    scale = Fraction(1)
    for processor in contract["processors"]:
        if processor["kind"] == "mask":
            for token in processor["tokens"]:
                if not isinstance(token, int) or not 0 <= token < len(values):
                    raise GreedyError("a masked token is not in the vocabulary")
                values[token] = None
        else:
            temperature = _number(processor["value"], "temperature")
            if temperature is None or temperature <= 0:
                raise GreedyError("temperature must be positive")
            values = [None if v is None else v / temperature for v in values]
            scale /= temperature
    return values, scale if epsilon_scale else Fraction(1)


def _argmax(values: Sequence[Fraction | None]) -> int | None:
    best: int | None = None
    best_value: Fraction | None = None
    for index, value in enumerate(values):
        if value is not None and (best_value is None or value > best_value):
            best, best_value = index, value
    return best


def _unavailable(reason: str, **extra: Any) -> dict[str, Any]:
    return {"outcome": "unavailable", "reason": reason, **extra}


def _bound_problem(bound: Mapping[str, Any], size: int) -> str | None:
    if bound.get("kind") not in ("uniform", "intervals"):
        raise GreedyError("bound kind must be uniform or intervals")
    if bound.get("scope") != "all_logits":
        return (
            "the bound does not cover every logit, so omitted competitors are unbounded"
        )
    if bound.get("sound") is not True:
        return (
            "an empirical bound (for example observed differences) is a diagnostic, "
            "not a certificate"
        )
    if bound["kind"] == "intervals" and (
        len(bound.get("lower", ())) != size or len(bound.get("upper", ())) != size
    ):
        return "the intervals do not cover the vocabulary"
    return None


def decide(
    contract: Mapping[str, Any],
    reference: Sequence[Any],
    bound: Mapping[str, Any],
) -> dict[str, Any]:
    """Certify (or not) the next greedy token for one fixed context."""

    contract = validate_contract(contract)
    provenance = {
        k: bound.get(k) for k in ("kind", "method", "source", "scope", "sound")
    }
    base = {"schema": CERTIFICATE_SCHEMA, "version": VERSION, "bound": provenance}
    unsupported = _support(contract)
    if unsupported:
        return {**base, **_unavailable(unsupported)}
    size = contract["vocab_size"]
    if len(reference) != size:
        return {
            **base,
            **_unavailable("the reference logits omit part of the vocabulary"),
        }
    problem = _bound_problem(bound, size)
    if problem:
        return {**base, **_unavailable(problem)}
    exact = [_number(v, f"reference[{i}]") for i, v in enumerate(reference)]
    logits, scale = _processed(contract, exact, True)
    top = _argmax(logits)
    if top is None:
        return {**base, **_unavailable("every token is masked")}
    if bound["kind"] == "uniform":
        epsilon = _number(bound.get("epsilon"), "epsilon")
        if epsilon is None or epsilon < 0:
            raise GreedyError("epsilon must be a non-negative number")
        return {**base, **_uniform(logits, top, epsilon * scale)}
    return {**base, **_intervals(contract, logits, top, bound)}


def _uniform(
    logits: list[Fraction | None], top: int, epsilon: Fraction
) -> dict[str, Any]:
    leader = logits[top]
    assert leader is not None
    need = 2 * epsilon
    closest: Fraction | None = None
    for j, value in enumerate(logits):
        if j == top or value is None:
            continue
        gap = leader - value
        closest = gap if closest is None else min(closest, gap)
        if gap < need or (gap == need and j < top):
            return {
                "outcome": "uncertified",
                "token": top,
                "competitor": j,
                "margin": str(gap),
                "required": str(need),
                "reason": "the margin does not exceed twice the bound"
                + (
                    " (equality, and the competitor wins the tie)"
                    if gap == need
                    else ""
                ),
            }
    margin = "inf" if closest is None else str(closest)
    return {"outcome": "stable", "token": top, "margin": margin, "required": str(need)}


def _intervals(
    contract: Mapping[str, Any],
    reference: list[Fraction | None],
    top: int,
    bound: Mapping[str, Any],
) -> dict[str, Any]:
    lower = [_number(v, f"lower[{i}]") for i, v in enumerate(bound["lower"])]
    upper = [_number(v, f"upper[{i}]") for i, v in enumerate(bound["upper"])]
    lower, _ = _processed(contract, lower, False)
    upper, _ = _processed(contract, upper, False)
    for i, (low, high) in enumerate(zip(lower, upper, strict=True)):
        if (low is None) != (high is None):
            raise GreedyError(f"interval {i} is malformed")
        if low is None or high is None:
            continue
        if low > high:
            raise GreedyError(f"interval {i} is malformed")
    winner = _interval_winner(lower, upper)
    if winner is None:
        return {
            "outcome": "uncertified",
            "token": top,
            "reason": "no token's interval is strictly above every other interval",
        }
    outcome = "stable" if winner == top else "certified_change"
    return {"outcome": outcome, "token": top, "certified_token": winner}


def _interval_winner(
    lower: list[Fraction | None], upper: list[Fraction | None]
) -> int | None:
    for t, low in enumerate(lower):
        if low is None:
            continue
        if all(
            j == t or high is None or low > high or (low == high and t < j)
            for j, high in enumerate(upper)
        ):
            return t
    return None


# --- trajectories and coverage ----------------------------------------------------


def certify_trajectory(
    contract: Mapping[str, Any], steps: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Induction over shared prefixes: every step, through termination, must be stable."""

    contract = validate_contract(contract)
    if not steps:
        return _partial([], "no steps")
    context = list(steps[0]["context"])
    certified: list[int] = []
    for index, step in enumerate(steps):
        if list(step["context"]) != context:
            return _partial(
                certified, f"step {index} context is not the certified prefix"
            )
        local = decide(contract, step["reference_logits"], step["bound"])
        if local["outcome"] != "stable":
            reason = local.get("reason", "")
            return _partial(certified, f"step {index} is {local['outcome']}: {reason}")
        token = local["token"]
        certified.append(token)
        context.append(token)
        if (
            token == contract["eos_token"]
            or len(certified) == contract["max_new_tokens"]
        ):
            if index != len(steps) - 1:
                return _partial(certified, "steps continue after termination")
            stop = "eos" if token == contract["eos_token"] else "max_new_tokens"
            return {
                "outcome": "certified",
                "certified_prefix": len(certified),
                "tokens": certified,
                "terminated": True,
                "stop": stop,
            }
    return _partial(certified, "the trajectory ends before EOS or max_new_tokens")


def _partial(tokens: list[int], reason: str) -> dict[str, Any]:
    return {
        "outcome": "partial",
        "certified_prefix": len(tokens),
        "tokens": tokens,
        "terminated": False,
        "reason": reason + "; local certificates only, not a sequence guarantee",
    }


def coverage(
    declared: Iterable[str], certificates: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """Certified stability coverage with an explicit denominator (no threshold)."""

    ids = sorted(set(declared))
    counts = dict.fromkeys(OUTCOMES, 0)
    for context_id in ids:
        if context_id in certificates:
            counts[certificates[context_id]["outcome"]] += 1
    methods = {
        str(c["bound"].get("method")) for c in certificates.values() if c.get("bound")
    }
    return {
        "denominator": len(ids),
        **counts,
        "missing": [c for c in ids if c not in certificates],
        "undeclared": sorted(set(certificates) - set(ids)),
        "certified_stable_fraction": f"{counts['stable']}/{len(ids)}",
        "methods": sorted(methods),
        "checker_version": VERSION,
    }


# --- why empirical margins are not certificates --------------------------------------


def insufficiency_examples() -> dict[str, dict[str, Any]]:
    """Two exact counterexamples to tempting but unsound certification rules."""

    F = Fraction
    examples: dict[str, dict[str, Any]] = {
        # The top-2 margin looks safe, but token 3 sits outside the captured
        # top-k and is within the true sound bound of the leader.
        "top_k_only": {
            "reference": [F(10), F("9.5"), F(0), F("9.9"), F(0)],
            "candidate": [F("9.94"), F("9.5"), F(0), F("9.96"), F(0)],
            "naive_rule": "captured top-2 (tokens 0, 1): margin 0.5 > 2 * 0.06",
            "sound_bound": F("0.06"),
        },
        # Differences observed on sampled tokens are small, but the bound
        # that actually covers the unsampled competitor (token 2) is larger.
        "sampled_difference": {
            "reference": [F(4), F(1), F("3.9"), F(0)],
            "candidate": [F("3.95"), F(1), F("3.97"), F(0)],
            "naive_rule": "max observed difference on sampled tokens [0, 1, 3] is 0.05; "
            "margin 0.1 >= 2 * 0.05",
            "sound_bound": F("0.07"),
        },
    }
    for example in examples.values():
        reference, candidate = example["reference"], example["candidate"]
        example["candidate_within_sound_bound"] = all(
            abs(c - r) <= example["sound_bound"]
            for c, r in zip(candidate, reference, strict=True)
        )
        example["reference_token"] = _argmax(reference)
        example["candidate_token"] = _argmax(candidate)
        example["reference"] = [str(v) for v in reference]
        example["candidate"] = [str(v) for v in candidate]
        example["sound_bound"] = str(example["sound_bound"])
    return examples


# --- CPU worked example: FP8 weights with the #284 certified bound ---------------------


def _matrix(rng: random.Random, rows: int, cols: int) -> list[list[Fraction]]:
    return [
        [Fraction(rng.randint(-96, 96), 64) for _ in range(cols)] for _ in range(rows)
    ]


def _dot(row: Sequence[Fraction], h: Sequence[Fraction]) -> Fraction:
    return sum((w * x for w, x in zip(row, h, strict=True)), Fraction(0))


def worked_example(
    seed: int = 0, vocab: int = 12, hidden: int = 6, steps: int = 8
) -> dict[str, Any]:
    """A toy exact model whose candidate uses FP8-quantized output weights.

    ``logits = W h(context)``, where ``h`` is an exact embedding of the last
    token. The candidate uses ``W' = deq(q(W, s))``. By #284,
    ``|W'_ik - W_ik| <= max(|W_ik| / 17, s / 1024)``, so
    ``|c_i - r_i| <= sum_k max(|W_ik| / 17, s / 1024) |h_k|``. That is a
    sound per-logit interval covering every logit. The candidate's actual
    logits are computed too and must lie inside the intervals.
    """

    rng = random.Random(seed)
    weights, embed = _matrix(rng, vocab, hidden), _matrix(rng, vocab, hidden)
    scale = max(abs(w) for row in weights for w in row) / numeric.MAX_FINITE
    quantized: list[list[Fraction]] = []
    for row in weights:
        restored = [numeric.dequantize(numeric.quantize(w, scale), scale) for w in row]
        quantized.append([value for value in restored if value is not None])
    slack = [[numeric.bound(w, scale) for w in row] for row in weights]
    eos = vocab - 1
    contract = {
        "schema": CONTRACT_SCHEMA,
        "vocab_size": vocab,
        "vocab_sha256": hashlib.sha256(
            "\n".join(f"tok{i}" for i in range(vocab)).encode()
        ).hexdigest(),
        "decoding": "greedy",
        "tie_break": "lowest_index",
        "processors": [{"kind": "mask", "tokens": [0]}],
        "eos_token": eos,
        "max_new_tokens": steps,
    }
    context: list[int] = [1]
    rows: list[dict[str, Any]] = []
    for _ in range(steps):
        h = embed[context[-1]]
        ref = [_dot(row, h) for row in weights]
        cand = [_dot(row, h) for row in quantized]
        radius = [_dot(row, [abs(x) for x in h]) for row in slack]
        if not all(abs(c - r) <= d for c, r, d in zip(cand, ref, radius, strict=True)):
            raise AssertionError(
                "the #284 bound failed to contain the candidate logits"
            )
        bound = {
            "kind": "intervals",
            "lower": [str(r - d) for r, d in zip(ref, radius, strict=True)],
            "upper": [str(r + d) for r, d in zip(ref, radius, strict=True)],
            "scope": "all_logits",
            "sound": True,
            "method": "fp8-e4m3 weight error (#284) propagated by exact interval arithmetic",
            "source": "metria.formal.greedy.worked_example",
        }
        local = decide(contract, [str(r) for r in ref], bound)
        masked, _ = _processed(contract, cand, False)
        rows.append(
            {
                "context": list(context),
                "reference_logits": [str(r) for r in ref],
                "bound": bound,
                "candidate_token": _argmax(masked),
                "certificate": local,
            }
        )
        context.append(local["token"])
        if local["token"] == eos:
            break
    ids = [f"step-{i}" for i in range(len(rows))] + ["step-unmeasured"]
    return {
        "seed": seed,
        "scale": str(scale),
        "contract": contract,
        "steps": rows,
        "trajectory": certify_trajectory(contract, rows),
        "coverage": coverage(
            ids, {f"step-{i}": r["certificate"] for i, r in enumerate(rows)}
        ),
    }


def documents(
    certificate: Mapping[str, Any], context_id: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Formal obligation and result for one fixed-context certificate."""

    from .contracts import (
        canonical_json,
        obligation_digest,
        validate_obligation,
        validate_result,
    )

    method = certificate["bound"].get("method")
    duty = validate_obligation(
        {
            "schema": "metria.formal_obligation.v1",
            "obligation_id": f"greedy.next-token.{context_id}",
            "property_id": "greedy.next_token_stability",
            "property_version": VERSION,
            "subject": {"scope": "model", "ref": f"fixed context {context_id}"},
            "spec_sha256": hashlib.sha256(CERTIFICATE_SCHEMA.encode()).hexdigest(),
            "assumptions": [
                {"id": "sound-bound", "statement": f"Bound provenance: {method}."},
                {
                    "id": "same-contract",
                    "statement": "Reference and candidate use the same greedy contract.",
                },
            ],
            "domain": {
                "kind": "unbounded",
                "description": "every candidate logit vector within the bound",
            },
        }
    )
    status = {
        "stable": "PROVED",
        "certified_change": "COUNTEREXAMPLE",
        "uncertified": "UNKNOWN",
        "unavailable": "UNSUPPORTED",
    }[certificate["outcome"]]
    evidence = hashlib.sha256(canonical_json(certificate).encode()).hexdigest()
    result: dict[str, Any] = {
        "schema": "metria.formal_result.v1",
        "obligation_id": duty["obligation_id"],
        "obligation_sha256": obligation_digest(duty),
        "status": status,
        "strength": "theorem" if status == "PROVED" else "none",
        "scope": "model",
        "backend": {"name": "metria-greedy-margin", "version": VERSION},
        "trust": "trusted_solver",
        "evidence_sha256": evidence,
        "assumption_witness": {
            "status": "justified",
            "justification": "The reference logits themselves lie within the bound.",
        },
    }
    if status == "COUNTEREXAMPLE":
        result["counterexample_sha256"] = evidence
    return duty, validate_result(result)
