"""Mandatory formal requirements in the release gate, and the gate's decision rule (#279).

A **trusted** formal policy (``metria.formal_policy.v1``), supplied by CI or a
release owner and never by the candidate, lists mandatory obligations with the
requirement each must meet, and optionally demands signed receipts (#278).
Formal evidence (results and receipts) is resolved per obligation to one
outcome: ``satisfied``, ``missing``, ``duplicate``, ``invalid``,
``not_satisfied``, ``receipt_missing`` or ``receipt_invalid``.

Eligibility is computed only by :func:`decide` from a small fact set, so the
rule that matters is tiny and model-checked exhaustively
(:func:`model_check`): over every combination of facts it equals the
independent specification :func:`specification`, and each deliberately
broken variant yields a counterexample. Parsing, fact extraction, the
enumerator and CI enforcement remain trusted; this does not prove all of the
gate's Python code.
"""

from __future__ import annotations

import itertools
import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .contracts import (
    FormalContractError,
    canonical_json,
    load_document,
    obligation_digest,
    satisfies,
    validate_obligation,
    validate_requirement,
    validate_result,
)

POLICY_SCHEMA = "metria.formal_policy.v1"
OUTCOMES = (
    "satisfied",
    "missing",
    "duplicate",
    "invalid",
    "not_satisfied",
    "receipt_missing",
    "receipt_invalid",
)
MAX_EVIDENCE_FILES = 1000
MAX_EVIDENCE_BYTES = 1_000_000


@dataclass(frozen=True)
class Facts:
    """Everything the gate's final decision depends on."""

    empirical_ok: bool
    policy_required: bool
    policy_present: bool
    mode: str
    outcomes: tuple[str, ...]


def decide(facts: Facts) -> tuple[bool, list[str]]:
    """The gate rule. Formal requirements apply in every mode."""

    codes = []
    if not facts.empirical_ok:
        codes.append("empirical_blocked")
    if facts.policy_required and not facts.policy_present:
        codes.append("formal_policy_missing")
    if facts.policy_present and not facts.outcomes:
        codes.append("formal_policy_empty")
    codes += [
        f"formal_{outcome}" for outcome in facts.outcomes if outcome != "satisfied"
    ]
    return not codes, codes


def specification(facts: Facts) -> bool:
    """Independent statement of when the gate may report ELIGIBLE."""

    every_obligation_satisfied = all(o == "satisfied" for o in facts.outcomes)
    policy_obeyed = facts.policy_present or not facts.policy_required
    nonempty_when_present = not facts.policy_present or len(facts.outcomes) > 0
    return (
        facts.empirical_ok
        and policy_obeyed
        and nonempty_when_present
        and every_obligation_satisfied
    )


def states(max_obligations: int = 3) -> Sequence[Facts]:
    rows = []
    for empirical, required, present, mode in itertools.product(
        (False, True), (False, True), (False, True), ("promotion", "verification")
    ):
        counts = range(max_obligations + 1) if present else (0,)
        for count in counts:
            for outcomes in itertools.product(OUTCOMES, repeat=count):
                rows.append(Facts(empirical, required, present, mode, outcomes))
    return rows


def model_check(
    rule: Callable[[Facts], tuple[bool, list[str]]] = decide, max_obligations: int = 3
) -> dict[str, Any]:
    """Exhaustively compare ``rule`` with the specification over every state."""

    explored = 0
    for facts in states(max_obligations):
        explored += 1
        eligible, _ = rule(facts)
        if eligible != specification(facts):
            return {
                "holds": False,
                "states": explored,
                "counterexample": {
                    "empirical_ok": facts.empirical_ok,
                    "policy_required": facts.policy_required,
                    "policy_present": facts.policy_present,
                    "mode": facts.mode,
                    "outcomes": list(facts.outcomes),
                    "rule_eligible": eligible,
                },
            }
    return {"holds": True, "states": explored, "counterexample": None}


def validate_policy(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping) or value.get("schema") != POLICY_SCHEMA:
        raise FormalContractError(f"formal policy must be a {POLICY_SCHEMA} object")
    if set(value) - {"schema", "mandatory", "receipts"} or "mandatory" not in value:
        raise FormalContractError(
            "formal policy takes schema, mandatory and optional receipts"
        )
    mandatory = value["mandatory"]
    if not isinstance(mandatory, list) or not mandatory:
        raise FormalContractError(
            "formal policy must list at least one mandatory obligation"
        )
    entries = []
    seen = set()
    for index, item in enumerate(mandatory):
        if not isinstance(item, Mapping) or set(item) != {"requirement", "obligation"}:
            raise FormalContractError(
                f"mandatory[{index}] needs requirement and obligation"
            )
        obligation = validate_obligation(item["obligation"])
        requirement = validate_requirement(item["requirement"])
        if obligation["obligation_id"] in seen:
            raise FormalContractError(
                f"obligation {obligation['obligation_id']!r} is listed twice"
            )
        seen.add(obligation["obligation_id"])
        entries.append({"requirement": requirement, "obligation": obligation})
    receipts = value.get("receipts")
    if receipts is not None:
        if (
            not isinstance(receipts, Mapping)
            or set(receipts) - {"keys_env", "revoked_keys", "revoked_receipts"}
            or not isinstance(receipts.get("keys_env"), str)
        ):
            raise FormalContractError(
                "receipts needs keys_env and optional revocation lists"
            )
        for key in ("revoked_keys", "revoked_receipts"):
            items = receipts.get(key, [])
            if not isinstance(items, list) or not all(
                isinstance(x, str) for x in items
            ):
                raise FormalContractError(f"receipts.{key} must be a list of strings")
    return {
        "mandatory": entries,
        "receipts": None if receipts is None else dict(receipts),
    }


def load_evidence(directory: Path) -> dict[str, list[Any]]:
    """Formal documents in ``directory``, grouped by schema; bounded."""

    files = sorted(p for p in directory.glob("*.json") if p.is_file())
    if len(files) > MAX_EVIDENCE_FILES:
        raise FormalContractError("too many formal evidence files")
    groups: dict[str, list[Any]] = {"results": [], "receipts": [], "invalid": []}
    for path in files:
        if path.stat().st_size > MAX_EVIDENCE_BYTES:
            groups["invalid"].append(path.name)
            continue
        try:
            document = load_document(path.read_text(encoding="utf-8"))
        except (FormalContractError, UnicodeDecodeError):
            groups["invalid"].append(path.name)
            continue
        schema = document.get("schema") if isinstance(document, Mapping) else None
        if schema == "metria.formal_result.v1":
            groups["results"].append(document)
        elif schema == "metria.formal_receipt_envelope.v1":
            groups["receipts"].append(document)
    return groups


def _receipt_outcome(
    entry: Mapping[str, Any],
    result: Mapping[str, Any],
    receipts: Sequence[Mapping[str, Any]],
    settings: Mapping[str, Any],
    record: Mapping[str, Any] | None,
    now: datetime,
    environ: Mapping[str, str],
) -> tuple[str, list[str]]:
    from ..evidence_envelope import EnvelopeError, KeyRing
    from . import receipts as formal_receipts

    digest = obligation_digest(entry["obligation"])
    matching = [
        r
        for r in receipts
        if isinstance(r.get("payload"), Mapping)
        and r["payload"].get("obligation_sha256") == digest
    ]
    if not matching:
        return "receipt_missing", ["no receipt binds this obligation"]
    try:
        if record is None:
            raise FormalContractError("the bundle retained no candidate record")
        observed = formal_receipts.observed_subject(
            record, entry["requirement"]["scope"]
        )
    except FormalContractError as exc:
        return "receipt_invalid", [str(exc)]
    raw = environ.get(settings["keys_env"])
    if not raw:
        return "receipt_invalid", [
            f"{settings['keys_env']} (the receipt key ring) is not set"
        ]
    try:
        keyring = KeyRing.from_mapping(json.loads(raw))
    except (ValueError, EnvelopeError) as exc:
        return "receipt_invalid", [f"receipt key ring is invalid: {exc}"]
    failures: list[str] = []
    for envelope in matching:
        ok, reasons = formal_receipts.verify(
            envelope,
            obligation=entry["obligation"],
            result=result,
            requirement=entry["requirement"],
            observed=observed,
            keyring=keyring,
            now=now,
            revoked_keys=settings.get("revoked_keys", ()),
            revoked_receipts=settings.get("revoked_receipts", ()),
        )
        if ok:
            return "satisfied", []
        failures += reasons
    return "receipt_invalid", failures


def resolve(
    policy: Mapping[str, Any],
    evidence: Mapping[str, list[Any]],
    *,
    record: Mapping[str, Any] | None,
    now: datetime,
    environ: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """One outcome per mandatory obligation, with reasons."""

    environ = os.environ if environ is None else environ
    rows = []
    for entry in policy["mandatory"]:
        obligation_id = entry["obligation"]["obligation_id"]
        candidates = [
            r
            for r in evidence["results"]
            if isinstance(r, Mapping) and r.get("obligation_id") == obligation_id
        ]
        outcome, reasons = _outcome(entry, candidates)
        if outcome == "satisfied" and policy.get("receipts") is not None:
            outcome, reasons = _receipt_outcome(
                entry,
                candidates[0],
                evidence["receipts"],
                policy["receipts"],
                record,
                now,
                environ,
            )
        rows.append(
            {"obligation_id": obligation_id, "outcome": outcome, "reasons": reasons}
        )
    return rows


def _outcome(
    entry: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]]
) -> tuple[str, list[str]]:
    if not candidates:
        return "missing", ["no formal result was supplied"]
    if len(candidates) > 1:
        return "duplicate", [f"{len(candidates)} results claim this obligation"]
    try:
        validate_result(candidates[0])
        ok, reasons = satisfies(
            entry["requirement"], entry["obligation"], candidates[0]
        )
    except FormalContractError as exc:
        return "invalid", [str(exc)]
    return ("satisfied", []) if ok else ("not_satisfied", reasons)


def summary(rows: Sequence[Mapping[str, Any]]) -> str:
    return canonical_json([dict(row) for row in rows])


def apply_formal(
    decision: dict[str, Any],
    *,
    record: Mapping[str, Any] | None,
    policy: Mapping[str, Any] | None,
    evidence_dir: Path | None,
    require_policy: bool,
    now: datetime,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Fold mandatory formal requirements into a gate decision via :func:`decide`."""

    rows: list[dict[str, Any]] = []
    if policy is not None:
        evidence = (
            load_evidence(evidence_dir)
            if evidence_dir is not None
            else {"results": [], "receipts": [], "invalid": []}
        )
        rows = resolve(policy, evidence, record=record, now=now, environ=environ)
    facts = Facts(
        empirical_ok=bool(decision["eligible"]),
        policy_required=require_policy,
        policy_present=policy is not None,
        mode=decision["mode"],
        outcomes=tuple(row["outcome"] for row in rows),
    )
    eligible, codes = decide(facts)
    reasons = list(decision["reasons"])
    if "formal_policy_missing" in codes:
        reasons.append("a trusted formal policy is required but was not supplied")
    for row in rows:
        if row["outcome"] != "satisfied":
            detail = "; ".join(row["reasons"])
            reasons.append(
                f"formal obligation {row['obligation_id']}: {row['outcome']} ({detail})"
            )
    updated = {
        **decision,
        "eligible": eligible,
        "decision": "ELIGIBLE" if eligible else "BLOCKED",
        "reasons": reasons,
    }
    if policy is not None or require_policy:
        updated["formal"] = {
            "policy_present": policy is not None,
            "obligations": rows,
            "decision_codes": codes,
        }
    return updated
