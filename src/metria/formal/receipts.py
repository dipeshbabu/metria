"""Signed formal receipts bound to exact artifacts (#278, staged).

A receipt is reusable *proof identity*: a signed statement that one result
discharges one obligation under one trusted requirement, for one exact
subject (source revision, binary, image, model files, adapter, compile flags,
numerics environment). It says nothing about a running deployment.

Each run must independently establish *correspondence*: its observed subject
(from Metria's own hashing or a verified host collector) must match the
receipt for every identity field the requirement names. A field that is only
claimed (an operator declaration or a server's self-report) never counts: hash
equality reported by the thing being verified is not authenticity.

Trust roots are explicit: a key ring (HMAC shared secrets or Ed25519 public
keys, reusing the evidence-envelope primitives), revoked key IDs and revoked
receipt digests. Missing trust is an error, never a pass.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
from collections.abc import Iterable, Mapping
from datetime import datetime, timedelta, timezone
from typing import Any

from ..evidence_envelope import (
    EnvelopeError,
    KeyRing,
    TrustedKey,
    _timestamp,
    _verify_signature,
    canonical_bytes,
)
from .contracts import (
    SCOPES,
    SUBJECT_FIELDS,
    FormalContractError,
    canonical_json,
    obligation_digest,
    validate_obligation,
    validate_requirement,
    validate_result,
)

RECEIPT_SCHEMA = "metria.formal_receipt.v1"
ENVELOPE_SCHEMA = "metria.formal_receipt_envelope.v1"
SUBJECT_SCHEMA = "metria.formal_subject.v1"
AUTHORITIES = ("observed", "claimed")
MAX_SKEW = timedelta(seconds=60)
_SHA = re.compile(r"[0-9a-f]{64}")
_PATTERNS = {
    "source_revision": re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}"),
    "image_digest": re.compile(r"sha256:[0-9a-f]{64}"),
}


def _digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _identity_value(field: str, value: Any) -> Any:
    if field == "adapter":
        if (
            not isinstance(value, Mapping)
            or set(value) != {"name", "version"}
            or not all(
                isinstance(v, str) and v and len(v) <= 100 for v in value.values()
            )
        ):
            raise FormalContractError("subject adapter needs name and version")
        return {"name": value["name"], "version": value["version"]}
    pattern = _PATTERNS.get(field, _SHA)
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise FormalContractError(f"subject {field} has an invalid digest")
    return value


def validate_subject(value: Any, *, with_authority: bool) -> dict[str, Any]:
    """A subject identity; observed subjects also carry per-field authority."""

    if not isinstance(value, Mapping) or value.get("schema") != SUBJECT_SCHEMA:
        raise FormalContractError(f"subject must be a {SUBJECT_SCHEMA} object")
    if set(value) != {"schema", "scope", "fields"}:
        raise FormalContractError("subject needs exactly schema, scope and fields")
    if value["scope"] not in SCOPES:
        raise FormalContractError("subject scope must be one of " + ", ".join(SCOPES))
    fields = value["fields"]
    if (
        not isinstance(fields, Mapping)
        or not fields
        or set(fields) - set(SUBJECT_FIELDS)
    ):
        raise FormalContractError("subject fields must be known identity fields")
    normalized: dict[str, Any] = {}
    for field, entry in fields.items():
        if with_authority:
            if not isinstance(entry, Mapping) or set(entry) != {"value", "authority"}:
                raise FormalContractError(f"observed {field} needs value and authority")
            if entry["authority"] not in AUTHORITIES:
                raise FormalContractError(
                    f"observed {field} authority must be observed or claimed"
                )
            normalized[field] = {
                "value": _identity_value(field, entry["value"]),
                "authority": entry["authority"],
            }
        else:
            normalized[field] = _identity_value(field, entry)
    return {"schema": SUBJECT_SCHEMA, "scope": value["scope"], "fields": normalized}


def issue(
    obligation: Mapping[str, Any],
    result: Mapping[str, Any],
    requirement: Mapping[str, Any],
    subject: Mapping[str, Any],
    key: TrustedKey,
    *,
    issued_at: datetime,
    valid_for: timedelta,
) -> dict[str, Any]:
    """Sign a receipt. Only HMAC keys sign here; Ed25519 signing stays external."""

    if key.algorithm != "hmac-sha256":
        raise FormalContractError("receipts are signed here with HMAC keys only")
    if not timedelta(0) < valid_for <= timedelta(days=366):
        raise FormalContractError(
            "receipt validity must be positive and at most a year"
        )
    duty = validate_obligation(obligation)
    payload = {
        "schema": RECEIPT_SCHEMA,
        "obligation_sha256": obligation_digest(duty),
        "result_sha256": _digest(validate_result(result)),
        "requirement_sha256": _digest(validate_requirement(requirement)),
        "subject": validate_subject(subject, with_authority=False),
        "issued_at": issued_at.astimezone(timezone.utc).isoformat(),
        "expires_at": (issued_at + valid_for).astimezone(timezone.utc).isoformat(),
    }
    signature = hmac.new(
        key.material, canonical_bytes(payload), hashlib.sha256
    ).digest()
    return {
        "schema": ENVELOPE_SCHEMA,
        "key_id": key.key_id,
        "algorithm": key.algorithm,
        "payload": payload,
        "signature": base64.b64encode(signature).decode("ascii"),
    }


def receipt_digest(envelope: Mapping[str, Any]) -> str:
    return _digest(envelope.get("payload"))


def _authentic(
    envelope: Mapping[str, Any],
    keyring: KeyRing,
    revoked_keys: Iterable[str],
    revoked_receipts: Iterable[str],
) -> tuple[Mapping[str, Any] | None, list[str]]:
    if (
        not isinstance(envelope, Mapping)
        or set(envelope)
        != {
            "schema",
            "key_id",
            "algorithm",
            "payload",
            "signature",
        }
        or envelope.get("schema") != ENVELOPE_SCHEMA
    ):
        return None, ["the receipt envelope is malformed"]
    key = keyring.keys.get(envelope["key_id"])
    if key is None:
        return None, ["the receipt is signed by an unknown key"]
    if envelope["key_id"] in set(revoked_keys):
        return None, ["the receipt's signing key is revoked"]
    if key.algorithm != envelope["algorithm"]:
        return None, ["the receipt's algorithm does not match its key"]
    payload = envelope["payload"]
    try:
        signature = base64.b64decode(envelope["signature"], validate=True)
        valid = isinstance(payload, Mapping) and _verify_signature(
            key, canonical_bytes(payload), signature
        )
    except (ValueError, TypeError, EnvelopeError):
        valid = False
    if not valid:
        return None, ["the receipt signature is invalid"]
    if receipt_digest(envelope) in set(revoked_receipts):
        return None, ["the receipt is revoked"]
    if payload.get("schema") != RECEIPT_SCHEMA:
        return None, ["the receipt payload has an unsupported schema"]
    return payload, []


def _freshness(payload: Mapping[str, Any], now: datetime) -> list[str]:
    try:
        issued = _timestamp(payload.get("issued_at"), "issued_at")
        expires = _timestamp(payload.get("expires_at"), "expires_at")
    except EnvelopeError as exc:
        return [str(exc)]
    reasons = []
    if issued > now + MAX_SKEW:
        reasons.append("the receipt was issued in the future")
    if now >= expires:
        reasons.append(f"the receipt expired at {payload['expires_at']}")
    return reasons


def _correspondence(
    receipt_subject: Mapping[str, Any],
    observed: Mapping[str, Any],
    required: Iterable[str],
) -> list[str]:
    reasons = []
    if observed["scope"] != receipt_subject["scope"]:
        reasons.append("the observed subject scope differs from the receipt")
    for field in required:
        expected = receipt_subject["fields"].get(field)
        seen = observed["fields"].get(field)
        if expected is None:
            reasons.append(f"the receipt does not bind {field}")
        elif seen is None:
            reasons.append(f"this run did not observe {field}")
        elif seen["authority"] != "observed":
            reasons.append(f"{field} is only claimed, not observed")
        elif seen["value"] != expected:
            reasons.append(f"{field} differs from the receipt (substituted artifact)")
    return reasons


def verify(
    envelope: Mapping[str, Any],
    *,
    obligation: Mapping[str, Any],
    result: Mapping[str, Any],
    requirement: Mapping[str, Any],
    observed: Mapping[str, Any],
    keyring: KeyRing,
    now: datetime,
    revoked_keys: Iterable[str] = (),
    revoked_receipts: Iterable[str] = (),
) -> tuple[bool, list[str]]:
    """Whether a receipt authorizes this run's use of the result.

    Fails closed with every reason: authenticity and revocation first, then
    freshness, binding to the exact obligation/result/requirement, scope, and
    per-field correspondence with this run's *observed* subject.
    """

    payload, reasons = _authentic(envelope, keyring, revoked_keys, revoked_receipts)
    if payload is None:
        return False, reasons
    need = validate_requirement(requirement)
    reasons += _freshness(payload, now)
    if payload.get("obligation_sha256") != obligation_digest(obligation):
        reasons.append(
            "the receipt is for a different obligation (changed spec or assumptions)"
        )
    if payload.get("result_sha256") != _digest(validate_result(result)):
        reasons.append("the receipt is for a different result (tampered proof)")
    if payload.get("requirement_sha256") != _digest(need):
        reasons.append("the receipt was issued under a different policy requirement")
    try:
        bound = validate_subject(payload.get("subject"), with_authority=False)
        seen = validate_subject(observed, with_authority=True)
    except FormalContractError as exc:
        return False, [*reasons, str(exc)]
    if bound["scope"] != need["scope"]:
        reasons.append("the receipt subject scope does not meet the requirement scope")
    required = need.get("subject_fields")
    if not required:
        reasons.append(
            "the requirement names no subject fields, so correspondence is unproven"
        )
    else:
        reasons += _correspondence(bound, seen, required)
    return not reasons, reasons


_COLLECTOR_FIELDS = {
    "model.files": "model_files_sha256",
    "environment.numerics": "numerics_environment_sha256",
}


def observed_subject(record: Mapping[str, Any], scope: str) -> dict[str, Any]:
    """This run's subject identity, with authority per field.

    Observed: facts from a verified, stable host collector and the numerics
    environment Metria recorded itself. Claimed: requested model pins (the
    server never attested to loading them). Observed wins when both exist.
    """

    observed_record = record.get("observed") or {}
    fields: dict[str, dict[str, Any]] = {}
    pins = ((record.get("requested") or {}).get("model") or {}).get("files")
    if isinstance(pins, Mapping) and pins:
        fields["model_files_sha256"] = {
            "value": _digest(dict(pins)),
            "authority": "claimed",
        }
    numerics = observed_record.get("numerics_environment")
    if isinstance(numerics, Mapping):
        fields["numerics_environment_sha256"] = {
            "value": _digest(dict(numerics)),
            "authority": "observed",
        }
    collector = observed_record.get("collector")
    if (
        isinstance(collector, Mapping)
        and collector.get("verified") is True
        and collector.get("stable") is True
        and isinstance(collector.get("facts"), Mapping)
    ):
        facts = collector["facts"]
        for fact, field in _COLLECTOR_FIELDS.items():
            if isinstance(facts.get(fact), Mapping):
                fields[field] = {
                    "value": _digest(dict(facts[fact])),
                    "authority": "observed",
                }
        image = facts.get("image.digest")
        if isinstance(image, str) and _PATTERNS["image_digest"].fullmatch(image):
            fields["image_digest"] = {"value": image, "authority": "observed"}
    if not fields:
        raise FormalContractError("the run retained no subject identity")
    return {"schema": SUBJECT_SCHEMA, "scope": scope, "fields": fields}
