"""Retained model-check artifact for the gate's fail-closed rule (#279).

``build`` model-checks :func:`metria.formal.gate_policy.decide` exhaustively
against the independent specification and returns a formal obligation,
result and report. The result is ``PROVED``/``exhaustive`` over the stated
finite state space; its trust is ``trusted_solver`` because the enumerator
is Metria's own code, not an independently checked proof.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .contracts import (
    canonical_json,
    obligation_digest,
    validate_obligation,
    validate_result,
)
from .gate_policy import OUTCOMES, model_check

MAX_OBLIGATIONS = 3
_SPEC = (
    "ELIGIBLE implies: no empirical block reason; a trusted formal policy is "
    "present whenever one is required; a present policy lists at least one "
    "mandatory obligation; and every mandatory obligation's outcome is "
    "satisfied. The rule is identical in promotion and verification modes, "
    "and ELIGIBLE holds exactly when these conditions hold."
)
ASSUMPTIONS = (
    (
        "facts-complete",
        "The gate decides eligibility only through decide() over the Facts fields.",
    ),
    (
        "outcome-domain",
        "Every resolved obligation outcome is one of: " + ", ".join(OUTCOMES) + ".",
    ),
    (
        "obligation-bound",
        f"A policy lists at most {MAX_OBLIGATIONS} mandatory obligations in the checked space; the rule treats each independently.",
    ),
)


def obligation() -> dict[str, Any]:
    return validate_obligation(
        {
            "schema": "metria.formal_obligation.v1",
            "obligation_id": "gate.fail-closed",
            "property_id": "metria.gate.fail_closed",
            "property_version": "1",
            "subject": {
                "scope": "implementation",
                "ref": "metria.formal.gate_policy.decide",
            },
            "spec_sha256": hashlib.sha256(_SPEC.encode()).hexdigest(),
            "assumptions": [{"id": i, "statement": s} for i, s in ASSUMPTIONS],
            "domain": {
                "kind": "finite_state",
                "description": "all combinations of empirical result, policy required/present, "
                f"mode, and 0-{MAX_OBLIGATIONS} obligation outcomes",
            },
        }
    )


def build() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    check = model_check(max_obligations=MAX_OBLIGATIONS)
    report = {
        "schema": "metria.gate_model_check.v1",
        "specification": _SPEC,
        "max_obligations": MAX_OBLIGATIONS,
        "outcomes": list(OUTCOMES),
        **check,
    }
    duty = obligation()
    status = "PROVED" if check["holds"] else "COUNTEREXAMPLE"
    result: dict[str, Any] = {
        "schema": "metria.formal_result.v1",
        "obligation_id": duty["obligation_id"],
        "obligation_sha256": obligation_digest(duty),
        "status": status,
        "strength": "exhaustive" if check["holds"] else "none",
        "scope": "implementation",
        "backend": {"name": "metria-exhaustive-enumeration", "version": "1"},
        "trust": "trusted_solver",
        "evidence_sha256": hashlib.sha256(canonical_json(report).encode()).hexdigest(),
        "assumption_witness": {
            "status": "justified",
            "justification": "Every enumerated state is a reachable gate input: each "
            "fact is set independently by bundle, policy and evidence validation.",
        },
    }
    if not check["holds"]:
        result["counterexample_sha256"] = hashlib.sha256(
            canonical_json(check["counterexample"]).encode()
        ).hexdigest()
    return duty, validate_result(result), report


def write_artifact(directory: Path) -> dict[str, Any]:
    if directory.exists():
        raise FileExistsError("output already exists; choose a new directory")
    directory.mkdir(parents=True)
    duty, result, report = build()
    for name, value in (
        ("obligation.json", duty),
        ("result.json", result),
        ("report.json", report),
    ):
        (directory / name).write_bytes((canonical_json(value) + "\n").encode("utf-8"))
    return report
