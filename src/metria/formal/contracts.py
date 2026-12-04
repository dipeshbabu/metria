"""Versioned formal obligations, results and requirements (#276).

Three documents, each strict (exact fields, no duplicate keys, known version):

* **Obligation** (``metria.formal_obligation.v1``): what must hold. A property
  ID and version, the subject and its claim scope (model, implementation,
  operation or deployment), the specification digest, named assumptions and
  the input/state domain.
* **Result** (``metria.formal_result.v1``): what a backend reported for one
  obligation, bound to the obligation's canonical digest. Its status is one
  of PROVED, BOUNDED_PASS, COUNTEREXAMPLE, UNKNOWN, UNSUPPORTED or ERROR.
* **Requirement** (``metria.formal_requirement.v1``): what a *trusted* release
  policy demands. Minimum proof strength, minimum bound, scope and trust.

``satisfies`` decides whether a result meets a requirement and always returns
reasons. It fails closed: only PROVED or BOUNDED_PASS can satisfy, a bounded
result never meets a stronger requirement or a deeper bound, a model-level
result never meets an implementation-level requirement, unchecked evidence
never counts, and assumptions must be shown non-vacuous by a satisfiable
witness or an explicit justification. NOT_REQUIRED is a policy decision, never
a backend result, so it is rejected here.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

OBLIGATION_SCHEMA = "metria.formal_obligation.v1"
RESULT_SCHEMA = "metria.formal_result.v1"
REQUIREMENT_SCHEMA = "metria.formal_requirement.v1"
SCOPES = ("model", "implementation", "operation", "deployment")
STATUSES = (
    "PROVED",
    "BOUNDED_PASS",
    "COUNTEREXAMPLE",
    "UNKNOWN",
    "UNSUPPORTED",
    "ERROR",
)
# Proof strength, weakest first. "none" accompanies non-passing statuses.
STRENGTHS = ("bounded", "exhaustive", "theorem")
TRUST = ("unchecked", "trusted_solver", "checked_certificate")
DOMAINS = ("enumerated", "finite_state", "bounded", "unbounded")
# Identity fields a requirement may demand of the verified subject (#278).
SUBJECT_FIELDS = (
    "adapter",
    "binary_sha256",
    "compile_flags_sha256",
    "image_digest",
    "model_files_sha256",
    "numerics_environment_sha256",
    "source_revision",
)
_ID = re.compile(r"[a-z][a-z0-9_.-]{0,127}")
_VERSION = re.compile(r"\d{1,4}(\.\d{1,4}){0,2}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_MAX_ASSUMPTIONS = 256


class FormalContractError(ValueError):
    """A formal document is malformed, unknown or inconsistent."""


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise FormalContractError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise FormalContractError(f"non-finite number {value}")


def load_document(text: str) -> Any:
    """Parse JSON strictly: duplicate keys and NaN/Infinity are errors."""

    try:
        return json.loads(
            text, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant
        )
    except FormalContractError:
        raise
    except (ValueError, RecursionError) as exc:
        raise FormalContractError(f"invalid JSON: {exc}") from None


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _fields(
    value: Any, required: set[str], optional: set[str], where: str
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise FormalContractError(f"{where} must be an object")
    missing = required - set(value)
    unknown = set(value) - required - optional
    if missing:
        raise FormalContractError(f"{where} is missing: {', '.join(sorted(missing))}")
    if unknown:
        raise FormalContractError(
            f"{where} has unknown fields: {', '.join(sorted(unknown))}"
        )
    return value


def _schema(value: Mapping[str, Any], expected: str, where: str) -> None:
    schema = value.get("schema")
    if schema == expected:
        return
    family = expected.rsplit(".v", 1)[0]
    if isinstance(schema, str) and schema.startswith(family + ".v"):
        raise FormalContractError(
            f"{where} version {schema} is not supported; expected {expected}"
        )
    raise FormalContractError(f"{where} schema must be {expected}")


def _text(value: Any, where: str, limit: int = 2000) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise FormalContractError(
            f"{where} must be nonempty text of at most {limit} characters"
        )
    return value


def _match(pattern: re.Pattern[str], value: Any, where: str, what: str) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise FormalContractError(f"{where} must be {what}")
    return value


def _choice(value: Any, options: Sequence[str], where: str) -> str:
    if value not in options:
        raise FormalContractError(f"{where} must be one of {', '.join(options)}")
    return str(value)


def _count(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise FormalContractError(f"{where} must be a positive integer")
    return value


def _assumptions(value: Any, where: str) -> list[dict[str, str]]:
    if not isinstance(value, list) or len(value) > _MAX_ASSUMPTIONS:
        raise FormalContractError(
            f"{where} must be a list of at most {_MAX_ASSUMPTIONS}"
        )
    seen: set[str] = set()
    result = []
    for index, item in enumerate(value):
        row = _fields(item, {"id", "statement"}, set(), f"{where}[{index}]")
        name = _match(_ID, row["id"], f"{where}[{index}].id", "a lowercase identifier")
        if name in seen:
            raise FormalContractError(f"{where} repeats assumption {name!r}")
        seen.add(name)
        result.append(
            {
                "id": name,
                "statement": _text(row["statement"], f"{where}[{index}].statement"),
            }
        )
    return result


def _domain(value: Any, where: str) -> dict[str, Any]:
    row = _fields(value, {"kind", "description"}, {"bound"}, where)
    kind = _choice(row["kind"], DOMAINS, f"{where}.kind")
    domain: dict[str, Any] = {
        "kind": kind,
        "description": _text(row["description"], f"{where}.description"),
    }
    if kind == "bounded":
        domain["bound"] = _count(row.get("bound"), f"{where}.bound")
    elif "bound" in row:
        raise FormalContractError(f"{where}.bound applies only to bounded domains")
    return domain


def validate_obligation(value: Any) -> dict[str, Any]:
    row = _fields(
        value,
        {
            "schema",
            "obligation_id",
            "property_id",
            "property_version",
            "subject",
            "spec_sha256",
            "assumptions",
            "domain",
        },
        set(),
        "obligation",
    )
    _schema(row, OBLIGATION_SCHEMA, "obligation")
    subject = _fields(row["subject"], {"scope", "ref"}, set(), "obligation.subject")
    return {
        "schema": OBLIGATION_SCHEMA,
        "obligation_id": _match(
            _ID,
            row["obligation_id"],
            "obligation.obligation_id",
            "a lowercase identifier",
        ),
        "property_id": _match(
            _ID, row["property_id"], "obligation.property_id", "a lowercase identifier"
        ),
        "property_version": _match(
            _VERSION,
            row["property_version"],
            "obligation.property_version",
            "a version such as 1 or 1.2",
        ),
        "subject": {
            "scope": _choice(subject["scope"], SCOPES, "obligation.subject.scope"),
            "ref": _text(subject["ref"], "obligation.subject.ref", 500),
        },
        "spec_sha256": _match(
            _DIGEST, row["spec_sha256"], "obligation.spec_sha256", "a lowercase SHA-256"
        ),
        "assumptions": _assumptions(row["assumptions"], "obligation.assumptions"),
        "domain": _domain(row["domain"], "obligation.domain"),
    }


def obligation_digest(obligation: Mapping[str, Any]) -> str:
    normalized = validate_obligation(obligation)
    return hashlib.sha256(canonical_json(normalized).encode()).hexdigest()


def _witness(value: Any, where: str) -> dict[str, str]:
    row = _fields(value, {"status"}, {"digest", "justification"}, where)
    status = _choice(
        row["status"],
        ("satisfiable", "justified", "unsatisfiable", "unknown"),
        f"{where}.status",
    )
    witness = {"status": status}
    if status == "satisfiable":
        witness["digest"] = _match(
            _DIGEST, row.get("digest"), f"{where}.digest", "a lowercase SHA-256"
        )
    if status == "justified":
        witness["justification"] = _text(
            row.get("justification"), f"{where}.justification"
        )
    return witness


_STATUS_STRENGTH = {
    "PROVED": ("exhaustive", "theorem"),
    "BOUNDED_PASS": ("bounded",),
    "COUNTEREXAMPLE": ("none",),
    "UNKNOWN": ("none",),
    "UNSUPPORTED": ("none",),
    "ERROR": ("none",),
}


def validate_result(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping) and value.get("status") == "NOT_REQUIRED":
        raise FormalContractError(
            "NOT_REQUIRED is a trusted policy decision, never a backend result"
        )
    row = _fields(
        value,
        {
            "schema",
            "obligation_id",
            "obligation_sha256",
            "status",
            "strength",
            "scope",
            "backend",
            "trust",
            "evidence_sha256",
            "assumption_witness",
        },
        {"bound", "counterexample_sha256", "limits"},
        "result",
    )
    _schema(row, RESULT_SCHEMA, "result")
    status = _choice(row["status"], STATUSES, "result.status")
    strength = _choice(row["strength"], (*STRENGTHS, "none"), "result.strength")
    if strength not in _STATUS_STRENGTH[status]:
        raise FormalContractError(
            f"result.strength {strength} is inconsistent with status {status}"
        )
    backend = _fields(row["backend"], {"name", "version"}, set(), "result.backend")
    result: dict[str, Any] = {
        "schema": RESULT_SCHEMA,
        "obligation_id": _match(
            _ID, row["obligation_id"], "result.obligation_id", "a lowercase identifier"
        ),
        "obligation_sha256": _match(
            _DIGEST,
            row["obligation_sha256"],
            "result.obligation_sha256",
            "a lowercase SHA-256",
        ),
        "status": status,
        "strength": strength,
        "scope": _choice(row["scope"], SCOPES, "result.scope"),
        "backend": {
            "name": _text(backend["name"], "result.backend.name", 100),
            "version": _text(backend["version"], "result.backend.version", 100),
        },
        "trust": _choice(row["trust"], TRUST, "result.trust"),
        "evidence_sha256": _match(
            _DIGEST,
            row["evidence_sha256"],
            "result.evidence_sha256",
            "a lowercase SHA-256",
        ),
        "assumption_witness": _witness(
            row["assumption_witness"], "result.assumption_witness"
        ),
    }
    if strength == "bounded":
        result["bound"] = _count(row.get("bound"), "result.bound")
    elif "bound" in row:
        raise FormalContractError("result.bound applies only to bounded results")
    if status == "COUNTEREXAMPLE":
        result["counterexample_sha256"] = _match(
            _DIGEST,
            row.get("counterexample_sha256"),
            "result.counterexample_sha256",
            "a lowercase SHA-256 of the replayable trace",
        )
    elif "counterexample_sha256" in row:
        raise FormalContractError(
            "result.counterexample_sha256 applies only to COUNTEREXAMPLE"
        )
    if "limits" in row:
        limits = _fields(row["limits"], set(), {"time_s", "memory_mb"}, "result.limits")
        result["limits"] = {
            key: _count(item, f"result.limits.{key}") for key, item in limits.items()
        }
    return result


def validate_requirement(value: Any) -> dict[str, Any]:
    row = _fields(
        value,
        {
            "schema",
            "property_id",
            "property_version",
            "min_strength",
            "scope",
            "min_trust",
        },
        {"min_bound", "subject_fields"},
        "requirement",
    )
    _schema(row, REQUIREMENT_SCHEMA, "requirement")
    strength = _choice(row["min_strength"], STRENGTHS, "requirement.min_strength")
    requirement: dict[str, Any] = {
        "schema": REQUIREMENT_SCHEMA,
        "property_id": _match(
            _ID, row["property_id"], "requirement.property_id", "a lowercase identifier"
        ),
        "property_version": _match(
            _VERSION,
            row["property_version"],
            "requirement.property_version",
            "a version such as 1 or 1.2",
        ),
        "min_strength": strength,
        "scope": _choice(row["scope"], SCOPES, "requirement.scope"),
        "min_trust": _choice(row["min_trust"], TRUST[1:], "requirement.min_trust"),
    }
    if strength == "bounded":
        requirement["min_bound"] = _count(row.get("min_bound"), "requirement.min_bound")
    elif "min_bound" in row:
        raise FormalContractError(
            "requirement.min_bound applies only to bounded requirements"
        )
    if "subject_fields" in row:
        fields = row["subject_fields"]
        if (
            not isinstance(fields, list)
            or not fields
            or len(set(map(str, fields))) != len(fields)
            or any(field not in SUBJECT_FIELDS for field in fields)
        ):
            raise FormalContractError(
                "requirement.subject_fields must list unique identity fields from: "
                + ", ".join(SUBJECT_FIELDS)
            )
        requirement["subject_fields"] = sorted(fields)
    return requirement


def satisfies(
    requirement: Mapping[str, Any],
    obligation: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[bool, list[str]]:
    """Whether ``result`` discharges ``obligation`` under ``requirement``.

    All three documents are re-validated. Returns (satisfied, reasons); every
    failed condition contributes a reason, so a refusal is always explained.
    """

    need = validate_requirement(requirement)
    duty = validate_obligation(obligation)
    got = validate_result(result)
    reasons = []
    if (duty["property_id"], duty["property_version"]) != (
        need["property_id"],
        need["property_version"],
    ):
        reasons.append("the obligation is for a different property or version")
    if got["obligation_id"] != duty["obligation_id"] or got[
        "obligation_sha256"
    ] != obligation_digest(duty):
        reasons.append("the result is bound to a different obligation")
    if got["status"] not in ("PROVED", "BOUNDED_PASS"):
        reasons.append(f"the result is {got['status']}")
    elif STRENGTHS.index(got["strength"]) < STRENGTHS.index(need["min_strength"]):
        reasons.append(
            f"a {got['strength']} result cannot meet a {need['min_strength']} requirement"
        )
    elif got["strength"] == "bounded" and got["bound"] < need.get("min_bound", 0):
        reasons.append(
            f"bound {got['bound']} is below the required {need['min_bound']}"
        )
    if got["scope"] != need["scope"] or duty["subject"]["scope"] != need["scope"]:
        reasons.append(
            f"scope {got['scope']} (subject {duty['subject']['scope']}) does not meet "
            f"the required {need['scope']} scope"
        )
    if TRUST.index(got["trust"]) < TRUST.index(need["min_trust"]):
        reasons.append(
            f"trust {got['trust']} is below the required {need['min_trust']}"
        )
    if got["assumption_witness"]["status"] not in ("satisfiable", "justified"):
        reasons.append(
            f"assumptions are {got['assumption_witness']['status']}: the result may be vacuous"
        )
    if duty["domain"]["kind"] == "unbounded" and got["strength"] == "bounded":
        reasons.append("a bounded exploration cannot cover an unbounded domain")
    return not reasons, reasons


def project(
    entries: Sequence[tuple[Mapping[str, Any], Mapping[str, Any], bool, Sequence[str]]],
) -> str:
    """Deterministic Markdown summary of (obligation, result, satisfied, reasons)."""

    lines = [
        "| Obligation | Property | Scope | Status | Strength | Trust | Satisfied |",
        "|---|---|---|---|---|---|---|",
    ]
    for obligation, result, satisfied, reasons in sorted(
        entries, key=lambda e: e[0]["obligation_id"]
    ):
        strength = result["strength"] + (
            f" (bound {result['bound']})" if "bound" in result else ""
        )
        verdict = "yes" if satisfied else "no: " + "; ".join(reasons)
        lines.append(
            f"| `{obligation['obligation_id']}` | `{obligation['property_id']}` v{obligation['property_version']} "
            f"| {result['scope']} | {result['status']} | {strength} | {result['trust']} | {verdict} |"
        )
    return "\n".join(lines) + "\n"
