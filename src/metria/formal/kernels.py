"""Kernel equivalence and safety evidence (#286, staged).

Metria does not become a symbolic compiler. Proofs about kernels come from
narrowly scoped **backends**, and Metria checks how far each proof reaches.

* ``metria.kernel_contract.v1`` is the backend-neutral contract. It fixes:
  - the claim (``exact_equivalence``, ``refinement``, ``bounded_numerical``,
    ``memory_safety`` or ``synchronization``);
  - the level the proof is about (``model`` < ``source`` < ``llvm_ir`` <
    ``ptx`` < ``sass`` < ``binary``);
  - the domain (shapes, dtypes, strides, alignment, masks);
  - the semantics (rounding, memory effects, concurrency) and the device/ISA;
  - the pinned artifacts (reference, candidate, compiler with flags, binary).
* ``qualify`` decides whether a proof covers a deployment *requirement*. A
  different claim, a lower level, an uncovered shape, another dtype, compiler
  or ISA, or a changed binary is rejected. A model- or IR-level proof never
  silently qualifies hardware execution.

Backends:

``metria-reduction`` (built in)
    Exact equivalence of a tiled integer dot product (int8 activations times
    int8 or int4 weights) against the reference, which accumulates
    sequentially in int32. The candidate uses narrower partial accumulators
    per tile (wrapping or saturating), then adds the tiles in int32.

    The check is sound and complete. Every product can reach its extremes
    simultaneously, so the reachable tile sums are exactly
    ``[k * min_product, k * max_product]``. The kernels are equivalent iff
    every tile sum fits its partial accumulator. Otherwise a concrete
    counterexample is built and executed under both semantics.
``alive2`` (external, optional)
    LLVM IR refinement through ``alive-tv``, run with Metria's bounded
    process runner and parsed conservatively. A missing tool, timeout,
    unsupported construct or incomplete proof is an explicit non-success
    status. Alive2 checks refinement at the IR level only, never PTX, SASS
    or the binary.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

CONTRACT_SCHEMA = "metria.kernel_contract.v1"
RECORD_SCHEMA = "metria.kernel_check.v1"
VERSION = "1"
CLAIMS = (
    "exact_equivalence",
    "refinement",
    "bounded_numerical",
    "memory_safety",
    "synchronization",
)
LEVELS = ("model", "source", "llvm_ir", "ptx", "sass", "binary")
STATUSES = ("PROVED", "COUNTEREXAMPLE", "UNKNOWN", "UNSUPPORTED", "ERROR")
_RANGES = {"int8": (-128, 127), "int4": (-8, 7), "int16": (-32768, 32767)}
_DIGEST_FIELDS = ("reference_sha256", "candidate_sha256")


class KernelError(ValueError):
    """A kernel contract or requirement is malformed."""


def _need(
    row: Any, fields: set[str], where: str, optional: frozenset[str] = frozenset()
) -> dict[str, Any]:
    if not isinstance(row, Mapping):
        raise KernelError(f"{where} must be an object")
    missing, unknown = fields - set(row), set(row) - fields - optional
    if missing or unknown:
        raise KernelError(
            f"{where}: missing {sorted(missing)} or unknown {sorted(unknown)} fields"
        )
    return dict(row)


def validate_contract(value: Any) -> dict[str, Any]:
    row = _need(
        value,
        {
            "schema",
            "kernel_id",
            "claim",
            "level",
            "domain",
            "semantics",
            "device",
            "artifacts",
            "checker",
        },
        "contract",
    )
    if row["schema"] != CONTRACT_SCHEMA:
        raise KernelError(f"contract schema must be {CONTRACT_SCHEMA}")
    if row["claim"] not in CLAIMS or row["level"] not in LEVELS:
        raise KernelError(f"claim must be one of {CLAIMS} and level one of {LEVELS}")
    domain = _need(
        row["domain"], {"n", "dtypes", "strides", "alignment", "masks"}, "domain"
    )
    low, high = (
        domain["n"]
        if isinstance(domain["n"], list) and len(domain["n"]) == 2
        else (0, -1)
    )
    if not (isinstance(low, int) and isinstance(high, int) and 1 <= low <= high):
        raise KernelError("domain.n must be [min, max] with 1 <= min <= max")
    _need(row["semantics"], {"rounding", "memory_effects", "concurrency"}, "semantics")
    _need(row["device"], {"isa"}, "device")
    artifacts = _need(
        row["artifacts"], {*_DIGEST_FIELDS, "compiler", "binary_sha256"}, "artifacts"
    )
    for name in _DIGEST_FIELDS:
        if not _is_digest(artifacts[name]):
            raise KernelError(f"artifacts.{name} must be a SHA-256")
    if artifacts["binary_sha256"] is not None and not _is_digest(
        artifacts["binary_sha256"]
    ):
        raise KernelError("artifacts.binary_sha256 must be a SHA-256 or null")
    if artifacts["compiler"] is not None:
        _need(
            artifacts["compiler"],
            {"name", "version", "flags_sha256"},
            "artifacts.compiler",
        )
    _need(row["checker"], {"name", "version"}, "checker")
    return row


def _is_digest(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def sha256(data: str | bytes) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


# --- qualification ------------------------------------------------------------------


def qualify(
    contract: Mapping[str, Any], status: str, requirement: Mapping[str, Any]
) -> tuple[bool, list[str]]:
    """Whether a proof (contract plus status) covers a deployment requirement."""

    proof = validate_contract(contract)
    need = _need(
        requirement,
        {"kernel_id", "claim", "min_level", "n", "dtypes", "isa"},
        "requirement",
        frozenset({"compiler", "binary_sha256", "candidate_sha256"}),
    )
    reasons = []
    if status != "PROVED":
        reasons.append(f"the proof status is {status}")
    if proof["kernel_id"] != need["kernel_id"] or proof["claim"] != need["claim"]:
        reasons.append("the proof is for a different kernel or claim")
    if LEVELS.index(proof["level"]) < LEVELS.index(need["min_level"]):
        reasons.append(
            f"a {proof['level']}-level proof cannot qualify {need['min_level']} execution"
        )
    low, high = proof["domain"]["n"]
    if not low <= need["n"][0] <= need["n"][1] <= high:
        reasons.append(
            f"shapes {need['n']} are outside the proved domain {proof['domain']['n']}"
        )
    if proof["domain"]["dtypes"] != need["dtypes"]:
        reasons.append(
            f"dtypes {need['dtypes']} differ from the proved {proof['domain']['dtypes']}"
        )
    if proof["device"]["isa"] not in ("any", need["isa"]):
        reasons.append(
            f"ISA {need['isa']} differs from the proved {proof['device']['isa']}"
        )
    artifacts = proof["artifacts"]
    for name in ("compiler", "binary_sha256", "candidate_sha256"):
        if name in need and need[name] != artifacts.get(name):
            reasons.append(
                f"{name.replace('_sha256', '')} differs from the proved artifact"
            )
    return not reasons, reasons


# --- built-in backend: tiled integer dot product -------------------------------------


def _products(dtypes: Sequence[str]) -> tuple[int, int]:
    (a_low, a_high), (b_low, b_high) = (_RANGES[d] for d in dtypes)
    corners = [a * b for a in (a_low, a_high) for b in (b_low, b_high)]
    return min(corners), max(corners)


def _fit(value: int, bits: int, mode: str) -> int:
    low, high = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    if mode == "saturate":
        return max(low, min(high, value))
    return (value - low) % (1 << bits) + low


def reference_dot(a: Sequence[int], b: Sequence[int]) -> int:
    total = 0
    for x, y in zip(a, b, strict=True):
        total = _fit(total + x * y, 32, "wrap")
    return total


def candidate_dot(a: Sequence[int], b: Sequence[int], spec: Mapping[str, Any]) -> int:
    tile, bits, mode = spec["tile"], spec["partial_bits"], spec["partial_mode"]
    total = 0
    for start in range(0, len(a), tile):
        partial = 0
        for x, y in zip(a[start : start + tile], b[start : start + tile], strict=True):
            partial = _fit(partial + x * y, bits, mode)
        total = _fit(total + partial, 32, "wrap")
    return total


def check_reduction(
    contract: Mapping[str, Any], spec: Mapping[str, Any]
) -> dict[str, Any]:
    """Sound and complete equivalence check for the tiled dot product."""

    row = validate_contract(contract)
    domain = row["domain"]
    if row["claim"] != "exact_equivalence":
        return _record(
            "UNSUPPORTED", f"the built-in backend does not check {row['claim']}"
        )
    if len(domain["dtypes"]) != 2 or any(d not in _RANGES for d in domain["dtypes"]):
        return _record("UNSUPPORTED", f"dtypes {domain['dtypes']} are not supported")
    if domain["strides"] != "contiguous" or domain["masks"] != "none":
        return _record("UNSUPPORTED", "only contiguous, unmasked inputs are supported")
    tile, bits = spec.get("tile"), spec.get("partial_bits")
    if (
        not isinstance(tile, int)
        or tile < 1
        or not isinstance(bits, int)
        or not 2 <= bits <= 32
    ):
        raise KernelError("spec needs tile >= 1 and partial_bits in 2..32")
    if spec.get("partial_mode") not in ("wrap", "saturate"):
        raise KernelError("spec.partial_mode must be wrap or saturate")
    low_p, high_p = _products(domain["dtypes"])
    terms = min(tile, domain["n"][1])
    limit_low, limit_high = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    facts = {
        "product_range": [low_p, high_p],
        "largest_tile": terms,
        "tile_sum_range": [terms * low_p, terms * high_p],
        "partial_range": [limit_low, limit_high],
    }
    if terms * high_p <= limit_high and terms * low_p >= limit_low:
        return _record(
            "PROVED", "every reachable tile sum fits the partial accumulator", facts
        )
    return _record(
        "COUNTEREXAMPLE",
        "a reachable tile sum overflows the partial accumulator",
        facts,
        _witness(domain, spec, terms, high_p if terms * high_p > limit_high else low_p),
    )


def _witness(
    domain: Mapping[str, Any], spec: Mapping[str, Any], terms: int, product: int
) -> dict[str, Any]:
    a_type, b_type = domain["dtypes"]
    pairs = [
        (x, y) for x in _RANGES[a_type] for y in _RANGES[b_type] if x * y == product
    ]
    x, y = pairs[0]
    n = max(domain["n"][0], terms)
    a = [x] * terms + [0] * (n - terms)
    b = [y] * terms + [0] * (n - terms)
    expected, got = reference_dot(a, b), candidate_dot(a, b, spec)
    if expected == got:  # pragma: no cover - completeness argument above
        raise AssertionError("the constructed witness does not separate the kernels")
    return {"n": n, "a": a, "b": b, "reference": expected, "candidate": got}


def _record(
    status: str,
    reason: str,
    facts: Mapping[str, Any] | None = None,
    witness: Any = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "schema": RECORD_SCHEMA,
        "backend": {"name": "metria-reduction", "version": VERSION},
        "status": status,
        "reason": reason,
    }
    if facts is not None:
        record["facts"] = dict(facts)
    if witness is not None:
        record["witness"] = witness
    return record


# --- external backend: Alive2 ------------------------------------------------------------

_ALIVE_RESULTS = (
    ("Transformation seems to be correct!", "PROVED", "refinement verified"),
    ("Transformation doesn't verify!", "COUNTEREXAMPLE", "refinement fails"),
    ("ERROR: Timeout", "UNKNOWN", "timeout"),
    ("Unsupported", "UNSUPPORTED", "unsupported construct"),
    ("Couldn't prove the correctness", "UNKNOWN", "incomplete proof"),
)


def run_alive2(
    source: Path,
    target: Path,
    *,
    command: Sequence[str] | None = None,
    timeout_s: float = 60,
) -> dict[str, Any]:
    """Run ``alive-tv`` on two LLVM IR files; every failure mode is explicit."""

    from ..processes import run_process

    record: dict[str, Any] = {
        "schema": RECORD_SCHEMA,
        "backend": {"name": "alive2", "version": None},
        "inputs": {
            "source_sha256": sha256(source.read_bytes()),
            "target_sha256": sha256(target.read_bytes()),
        },
    }
    tool = (
        list(command)
        if command
        else ([found] if (found := shutil.which("alive-tv")) else [])
    )
    if not tool:
        return {
            **record,
            "status": "UNSUPPORTED",
            "reason": "backend missing: alive-tv not found",
        }
    environment = {
        k: os.environ[k]
        for k in ("PATH", "SYSTEMROOT", "TEMP", "TMP")
        if k in os.environ
    }
    result = run_process(
        [*tool, str(source), str(target)],
        timeout_s=timeout_s,
        env=environment,
        merge_stderr=True,
        max_output_bytes=1 << 20,
    )
    record["output_sha256"] = sha256(result.stdout)
    record["output"] = result.stdout[-4000:]
    if result.timed_out:
        return {**record, "status": "UNKNOWN", "reason": "timeout"}
    if result.stdout_truncated:
        return {**record, "status": "ERROR", "reason": "output exceeded the limit"}
    for marker, status, reason in _ALIVE_RESULTS:
        if marker in result.stdout:
            if status == "PROVED" and "doesn't verify" in result.stdout:
                break  # mixed verdicts across functions: not a proof
            return {**record, "status": status, "reason": reason}
    return {
        **record,
        "status": "ERROR",
        "reason": f"unrecognized output (exit {result.returncode})",
    }


# --- formal documents ----------------------------------------------------------------


def documents(
    contract: Mapping[str, Any], record: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    from .contracts import (
        canonical_json,
        obligation_digest,
        validate_obligation,
        validate_result,
    )

    proof = validate_contract(contract)
    scope = "model" if proof["level"] in ("model", "source") else "implementation"
    duty = validate_obligation(
        {
            "schema": "metria.formal_obligation.v1",
            "obligation_id": f"kernel.{proof['kernel_id']}.{proof['claim'].replace('_', '-')}",
            "property_id": f"kernel.{proof['claim']}",
            "property_version": VERSION,
            "subject": {
                "scope": scope,
                "ref": f"{proof['kernel_id']} at {proof['level']} level",
            },
            "spec_sha256": sha256(canonical_json(proof)),
            "assumptions": [
                {"id": "semantics", "statement": canonical_json(proof["semantics"])},
                {"id": "device", "statement": canonical_json(proof["device"])},
            ],
            "domain": {
                "kind": "enumerated",
                "description": f"n in {proof['domain']['n']}, dtypes {proof['domain']['dtypes']}",
            },
        }
    )
    status = record["status"]
    result: dict[str, Any] = {
        "schema": "metria.formal_result.v1",
        "obligation_id": duty["obligation_id"],
        "obligation_sha256": obligation_digest(duty),
        "status": status,
        "strength": "exhaustive" if status == "PROVED" else "none",
        "scope": scope,
        "backend": {
            "name": record["backend"]["name"],
            "version": str(record["backend"]["version"] or "unpinned"),
        },
        "trust": "trusted_solver",
        "evidence_sha256": sha256(canonical_json(record)),
        "assumption_witness": {
            "status": "justified",
            "justification": "All-zero inputs at the smallest shape satisfy the domain.",
        },
    }
    if status == "COUNTEREXAMPLE":
        result["counterexample_sha256"] = sha256(
            canonical_json(record.get("witness") or record)
        )
    return duty, validate_result(result)


# --- retained qualification example ---------------------------------------------------


def _contract(
    kernel: str, dtypes: list[str], n: list[int], level: str = "model"
) -> dict[str, Any]:
    return {
        "schema": CONTRACT_SCHEMA,
        "kernel_id": kernel,
        "claim": "exact_equivalence",
        "level": level,
        "domain": {
            "n": n,
            "dtypes": dtypes,
            "strides": "contiguous",
            "alignment": 16,
            "masks": "none",
        },
        "semantics": {
            "rounding": "exact integer arithmetic; int32 accumulator wraps",
            "memory_effects": "reads a and b; writes one int32",
            "concurrency": "single thread per output",
        },
        "device": {"isa": "any"},
        "artifacts": {
            "reference_sha256": sha256("reference: sequential int32 dot product"),
            "candidate_sha256": sha256(f"candidate: {kernel}"),
            "compiler": None,
            "binary_sha256": None,
        },
        "checker": {"name": "metria-reduction", "version": VERSION},
    }


EXAMPLE_CASES: dict[str, tuple[list[str], dict[str, Any]]] = {
    "positive-int8xint4-tile16-int16": (
        ["int8", "int4"],
        {"tile": 16, "partial_bits": 16, "partial_mode": "wrap"},
    ),
    "negative-int8xint4-tile32-int16": (
        ["int8", "int4"],
        {"tile": 32, "partial_bits": 16, "partial_mode": "wrap"},
    ),
    "negative-int8xint4-tile32-int16-saturating": (
        ["int8", "int4"],
        {"tile": 32, "partial_bits": 16, "partial_mode": "saturate"},
    ),
    "negative-int8xint8-tile16-int16": (
        ["int8", "int8"],
        {"tile": 16, "partial_bits": 16, "partial_mode": "wrap"},
    ),
}


def example() -> dict[str, Any]:
    """Positive and negative controls plus qualification of the positive proof."""

    cases = {}
    for name, (dtypes, spec) in EXAMPLE_CASES.items():
        contract = _contract(name, dtypes, [1, 4096])
        record = check_reduction(contract, spec)
        cases[name] = {"contract": contract, "spec": spec, "record": record}
    positive = cases["positive-int8xint4-tile16-int16"]["contract"]
    base = {
        "kernel_id": positive["kernel_id"],
        "claim": "exact_equivalence",
        "min_level": "model",
        "n": [128, 4096],
        "dtypes": ["int8", "int4"],
        "isa": "sm_90",
    }
    requirements = {
        "model-level use within the domain": base,
        "hardware execution (binary level)": {**base, "min_level": "binary"},
        "larger shapes": {**base, "n": [128, 8192]},
        "int8 weights instead of int4": {**base, "dtypes": ["int8", "int8"]},
        "a different compiled binary": {**base, "binary_sha256": sha256("rebuilt")},
        "a different compiler": {
            **base,
            "compiler": {
                "name": "nvcc",
                "version": "12.4",
                "flags_sha256": sha256("-O3"),
            },
        },
    }
    status = cases["positive-int8xint4-tile16-int16"]["record"]["status"]
    qualification = {}
    for label, requirement in requirements.items():
        ok, reasons = qualify(positive, status, requirement)
        qualification[label] = {
            "requirement": requirement,
            "qualified": ok,
            "reasons": reasons,
        }
    return {"cases": cases, "qualification": qualification}
