"""Mandatory formal requirements in the release gate; model-checked rule (#279)."""

from __future__ import annotations

import copy
import dataclasses
import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from metria import gate
from metria.cli import main
from metria.evidence_envelope import TrustedKey
from metria.formal import contracts as fc
from metria.formal import gate_artifact, gate_policy
from metria.formal import receipts as fr
from metria.formal.gate_policy import Facts, decide

from .test_baseline import _bundle

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples/formal"
NOW = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)


def _load(name):
    return json.loads((EXAMPLE / f"{name}.json").read_text(encoding="utf-8"))


# --- the decision rule ----------------------------------------------------------


def test_rule_matches_the_specification_over_every_state():
    check = gate_policy.model_check()
    assert check == {"holds": True, "states": 3208, "counterexample": None}


def _mutant(transform):
    def rule(facts):
        return decide(transform(facts))

    return rule


MUTANTS = {
    "ignore empirical result": _mutant(
        lambda f: dataclasses.replace(f, empirical_ok=True)
    ),
    "ignore required policy": _mutant(
        lambda f: dataclasses.replace(f, policy_required=False)
    ),
    "verification mode skips formal": _mutant(
        lambda f: (
            dataclasses.replace(
                f, policy_required=False, policy_present=False, outcomes=()
            )
            if f.mode == "verification"
            else f
        )
    ),
    "empty policy passes": lambda f: (
        (True, [])
        if f.policy_present
        and not f.outcomes
        and f.empirical_ok
        and (f.policy_present or not f.policy_required)
        else decide(f)
    ),
    **{
        f"{outcome} treated as satisfied": _mutant(
            lambda f, o=outcome: dataclasses.replace(
                f, outcomes=tuple("satisfied" if x == o else x for x in f.outcomes)
            )
        )
        for outcome in gate_policy.OUTCOMES
        if outcome != "satisfied"
    },
}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_every_relaxed_guard_produces_a_counterexample(name):
    rule = MUTANTS[name]
    assert gate_policy.model_check(rule)["holds"] is False
    # The counterexample that matters is unsafe: the mutant says ELIGIBLE
    # where the specification forbids it.
    unsafe = [
        facts
        for facts in gate_policy.states()
        if rule(facts)[0] and not gate_policy.specification(facts)
    ]
    assert unsafe, name


def test_rule_reason_codes():
    facts = Facts(False, True, False, "verification", ())
    assert decide(facts) == (False, ["empirical_blocked", "formal_policy_missing"])
    facts = Facts(True, False, True, "promotion", ("satisfied", "missing", "duplicate"))
    assert decide(facts) == (False, ["formal_missing", "formal_duplicate"])
    assert decide(Facts(True, False, True, "promotion", ())) == (
        False,
        ["formal_policy_empty"],
    )
    assert decide(Facts(True, False, False, "promotion", ())) == (True, [])


def test_retained_artifact_regenerates_byte_for_byte():
    directory = ROOT / "artifacts/formal/gate-fail-closed"
    duty, result, report = gate_artifact.build()
    for name, value in (
        ("obligation.json", duty),
        ("result.json", result),
        ("report.json", report),
    ):
        assert (directory / name).read_bytes() == (
            fc.canonical_json(value) + "\n"
        ).encode()
    assert (result["status"], result["strength"], result["scope"]) == (
        "PROVED",
        "exhaustive",
        "implementation",
    )
    requirement = {
        "schema": "metria.formal_requirement.v1",
        "property_id": "metria.gate.fail_closed",
        "property_version": "1",
        "min_strength": "exhaustive",
        "scope": "implementation",
        "min_trust": "trusted_solver",
    }
    assert fc.satisfies(requirement, duty, result) == (True, [])


def test_artifact_records_a_counterexample_for_a_broken_rule(monkeypatch):
    monkeypatch.setattr(
        gate_artifact,
        "model_check",
        lambda max_obligations: gate_policy.model_check(
            MUTANTS["ignore empirical result"]
        ),
    )
    _, result, report = gate_artifact.build()
    assert result["status"] == "COUNTEREXAMPLE" and "counterexample_sha256" in result
    assert report["holds"] is False


# --- the gate ------------------------------------------------------------------


def _policy(*, requirement=None, receipts=None):
    policy = {
        "schema": "metria.formal_policy.v1",
        "mandatory": [
            {
                "requirement": requirement or _load("requirement"),
                "obligation": _load("obligation"),
            }
        ],
    }
    if receipts is not None:
        policy["receipts"] = receipts
    return policy


def _evidence(tmp_path, *documents, name="evidence"):
    directory = tmp_path / name
    directory.mkdir()
    for index, document in enumerate(documents):
        text = document if isinstance(document, str) else json.dumps(document)
        (directory / f"doc{index}.json").write_text(text, encoding="utf-8")
    return directory


@pytest.fixture
def passing(tmp_path):
    return _bundle(tmp_path)[0]


def _gate(bundle, **options):
    return gate.evaluate_gate(bundle, now=NOW, **options)[0]


def test_without_a_formal_policy_the_gate_is_unchanged(passing):
    plain = gate.evaluate_gate(passing)[0]
    assert plain["eligible"] and "formal" not in plain


def test_satisfied_mandatory_obligation_is_eligible(passing, tmp_path):
    decision = _gate(
        passing,
        formal_policy=_policy(),
        formal_evidence=_evidence(tmp_path, _load("result")),
    )
    assert decision["eligible"], decision["reasons"]
    assert decision["formal"]["obligations"] == [
        {"obligation_id": "kv.prefix-isolation", "outcome": "satisfied", "reasons": []}
    ]


def _status(result, status):
    changed = {**result, "status": status, "strength": "none"}
    changed.pop("bound", None)
    if status == "COUNTEREXAMPLE":
        changed["counterexample_sha256"] = "c" * 64
    return changed


@pytest.mark.parametrize(
    ("documents", "policy", "outcome"),
    [
        ((), None, "missing"),
        (("result", "result"), None, "duplicate"),
        (("UNKNOWN",), None, "not_satisfied"),
        (("COUNTEREXAMPLE",), None, "not_satisfied"),
        (("result",), {"min_bound": 10}, "not_satisfied"),
        (("result",), {"scope": "implementation"}, "not_satisfied"),
        ((("bad",),), None, "invalid"),
    ],
)
def test_empirical_pass_with_bad_formal_evidence_blocks(
    passing, tmp_path, documents, policy, outcome
):
    result = _load("result")
    docs = []
    for item in documents:
        if item == "result":
            docs.append(result)
        elif isinstance(item, tuple):
            docs.append({**result, "trust": "made-up"})
        else:
            docs.append(_status(result, item))
    requirement = {**_load("requirement"), **(policy or {})}
    for mode in ("promotion", "verification"):
        decision = _gate(
            passing,
            mode=mode,
            formal_policy=_policy(requirement=requirement),
            formal_evidence=_evidence(
                tmp_path, *docs, name=f"e-{mode}-{outcome}-{len(docs)}"
            ),
        )
        assert not decision["eligible"], (mode, decision)
        assert decision["formal"]["obligations"][0]["outcome"] == outcome


def test_required_policy_cannot_be_bypassed(passing, tmp_path):
    for mode in ("promotion", "verification"):
        decision = _gate(passing, mode=mode, require_formal_policy=True)
        assert not decision["eligible"]
        assert (
            "a trusted formal policy is required but was not supplied"
            in decision["reasons"]
        )
        assert decision["formal"]["decision_codes"] == ["formal_policy_missing"]


def test_formal_requirements_never_rescue_an_empirical_block(tmp_path):
    synthetic = _bundle(tmp_path, synthetic=True)[0]
    decision = _gate(
        synthetic,
        formal_policy=_policy(),
        formal_evidence=_evidence(tmp_path, _load("result")),
    )
    assert (
        not decision["eligible"]
        and "empirical_blocked" in decision["formal"]["decision_codes"]
    )
    missing = _gate(
        tmp_path / "nowhere",
        formal_policy=_policy(),
        formal_evidence=_evidence(tmp_path, _load("result"), name="e2"),
    )
    assert not missing["eligible"]


def test_evidence_loading_bounds_and_classification(tmp_path, monkeypatch):
    directory = _evidence(
        tmp_path, _load("result"), "{not json", '{"a": 1, "a": 2}', {"schema": "other"}
    )
    groups = gate_policy.load_evidence(directory)
    assert len(groups["results"]) == 1 and len(groups["invalid"]) == 2
    monkeypatch.setattr(gate_policy, "MAX_EVIDENCE_BYTES", 10)
    assert len(gate_policy.load_evidence(directory)["invalid"]) == 4
    monkeypatch.setattr(gate_policy, "MAX_EVIDENCE_FILES", 1)
    with pytest.raises(fc.FormalContractError, match="too many"):
        gate_policy.load_evidence(directory)


@pytest.mark.parametrize(
    ("policy", "match"),
    [
        ({"schema": "x"}, "metria.formal_policy.v1"),
        ({"schema": "metria.formal_policy.v1"}, "takes schema, mandatory"),
        ({"schema": "metria.formal_policy.v1", "mandatory": []}, "at least one"),
        (
            {"schema": "metria.formal_policy.v1", "mandatory": [{"requirement": {}}]},
            "needs requirement and obligation",
        ),
        ({**_policy(), "mandatory": _policy()["mandatory"] * 2}, "listed twice"),
        ({**_policy(), "receipts": {"keys_env": 1}}, "keys_env"),
        (
            {**_policy(), "receipts": {"keys_env": "K", "revoked_keys": "x"}},
            "list of strings",
        ),
        ({**_policy(), "extra": True}, "takes schema"),
    ],
)
def test_malformed_policies_are_rejected(policy, match):
    with pytest.raises(fc.FormalContractError, match=match):
        gate_policy.validate_policy(policy)


# --- receipts through the gate -------------------------------------------------

KEY = TrustedKey("gate-1", "hmac-sha256", b"g" * 32)
RING = json.dumps(
    {
        "gate-1": {
            "algorithm": "hmac-sha256",
            "key": "Z2dnZ2dnZ2dnZ2dnZ2dnZ2dnZ2dnZ2dnZ2dnZ2dnZ2c=",
        }
    }
)


def _receipt_setup():
    requirement = {
        **_load("requirement"),
        "subject_fields": ["numerics_environment_sha256"],
    }
    record = {
        "requested": {},
        "observed": {"numerics_environment": {"OMP_NUM_THREADS": "4"}},
    }
    observed = fr.observed_subject(record, "model")
    subject = {
        "schema": fr.SUBJECT_SCHEMA,
        "scope": "model",
        "fields": {
            "numerics_environment_sha256": observed["fields"][
                "numerics_environment_sha256"
            ]["value"]
        },
    }
    envelope = fr.issue(
        _load("obligation"),
        _load("result"),
        requirement,
        subject,
        KEY,
        issued_at=NOW,
        valid_for=timedelta(days=7),
    )
    policy = gate_policy.validate_policy(
        _policy(requirement=requirement, receipts={"keys_env": "RING"})
    )
    return policy, record, envelope


def _apply(policy, record, documents, tmp_path, environ, name):
    decision = {
        "eligible": True,
        "decision": "ELIGIBLE",
        "reasons": [],
        "mode": "promotion",
    }
    return gate_policy.apply_formal(
        decision,
        record=record,
        policy=policy,
        evidence_dir=_evidence(tmp_path, *documents, name=name),
        require_policy=False,
        now=NOW + timedelta(hours=1),
        environ=environ,
    )


def test_receipts_are_required_and_verified_when_policy_demands(tmp_path):
    assert KEY.material == b"g" * 32
    policy, record, envelope = _receipt_setup()
    good = _apply(
        policy, record, [_load("result"), envelope], tmp_path, {"RING": RING}, "a"
    )
    assert good["eligible"], good["reasons"]
    missing = _apply(policy, record, [_load("result")], tmp_path, {"RING": RING}, "b")
    assert missing["formal"]["obligations"][0]["outcome"] == "receipt_missing"
    no_ring = _apply(policy, record, [_load("result"), envelope], tmp_path, {}, "c")
    assert "RING (the receipt key ring) is not set" in no_ring["reasons"][0]
    bad_ring = _apply(
        policy, record, [_load("result"), envelope], tmp_path, {"RING": "{"}, "d"
    )
    assert "key ring is invalid" in bad_ring["reasons"][0]
    swapped = copy.deepcopy(record)
    swapped["observed"]["numerics_environment"]["OMP_NUM_THREADS"] = "8"
    drift = _apply(
        policy, swapped, [_load("result"), envelope], tmp_path, {"RING": RING}, "e"
    )
    assert not drift["eligible"] and "substituted artifact" in drift["reasons"][0]
    no_record = _apply(
        policy, None, [_load("result"), envelope], tmp_path, {"RING": RING}, "f"
    )
    assert "no candidate record" in no_record["reasons"][0]
    revoked = gate_policy.validate_policy(
        _policy(
            requirement=policy["mandatory"][0]["requirement"],
            receipts={"keys_env": "RING", "revoked_keys": ["gate-1"]},
        )
    )
    assert not _apply(
        revoked, record, [_load("result"), envelope], tmp_path, {"RING": RING}, "g"
    )["eligible"]


# --- CLI ------------------------------------------------------------------------


def _cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = main([str(a) for a in argv], stdout=out, stderr=err)
    return code, out.getvalue() + err.getvalue()


def test_cli_gate_with_formal_policy(passing, tmp_path):
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps(_policy()))
    evidence = _evidence(tmp_path, _load("result"))
    code, output = _cli(
        "gate",
        passing,
        "--formal-policy",
        policy,
        "--formal-evidence",
        evidence,
        "--json",
    )
    assert (
        code == 0
        and json.loads(output)["formal"]["obligations"][0]["outcome"] == "satisfied"
    )
    empty = _evidence(tmp_path, name="empty")
    code, output = _cli(
        "gate", passing, "--formal-policy", policy, "--formal-evidence", empty
    )
    assert code == 1 and "formal obligation kv.prefix-isolation: missing" in output
    code, output = _cli("gate", passing, "--require-formal-policy")
    assert code == 1
    code, output = _cli("formal", "check-gate")
    assert code == 0 and "holds over 3208 states" in output
    code, output = _cli("formal", "check-gate", "--output", tmp_path / "artifact")
    assert code == 0 and (tmp_path / "artifact" / "result.json").is_file()
    assert _cli("formal", "check-gate", "--output", tmp_path / "artifact")[0] == 2
