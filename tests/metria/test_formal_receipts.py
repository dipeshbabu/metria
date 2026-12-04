"""Formal receipts bound to exact artifacts and per-run correspondence (#278)."""

from __future__ import annotations

import base64
import copy
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from metria.evidence_envelope import KeyRing, TrustedKey
from metria.formal import contracts as fc
from metria.formal import receipts as fr

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples/formal"
NOW = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
KEY = TrustedKey("ci-receipts-1", "hmac-sha256", b"k" * 32)
RING = KeyRing({KEY.key_id: KEY})
BINARY = "b" * 64
MODEL = "a1" * 32


def _load(name):
    return json.loads((EXAMPLE / f"{name}.json").read_text(encoding="utf-8"))


def _requirement(**changes):
    requirement = _load("requirement")
    requirement.update(
        {"subject_fields": ["binary_sha256", "model_files_sha256"], **changes}
    )
    return requirement


def _subject(**fields):
    return {
        "schema": fr.SUBJECT_SCHEMA,
        "scope": "model",
        "fields": {"binary_sha256": BINARY, "model_files_sha256": MODEL, **fields},
    }


def _observed(binary=BINARY, model=MODEL, *, authority="observed", scope="model"):
    return {
        "schema": fr.SUBJECT_SCHEMA,
        "scope": scope,
        "fields": {
            "binary_sha256": {"value": binary, "authority": authority},
            "model_files_sha256": {"value": model, "authority": "observed"},
        },
    }


@pytest.fixture
def receipt():
    return fr.issue(
        _load("obligation"),
        _load("result"),
        _requirement(),
        _subject(),
        KEY,
        issued_at=NOW,
        valid_for=timedelta(days=30),
    )


def _verify(
    envelope,
    *,
    observed=None,
    requirement=None,
    obligation=None,
    result=None,
    **options,
):
    return fr.verify(
        envelope,
        obligation=obligation or _load("obligation"),
        result=result or _load("result"),
        requirement=requirement or _requirement(),
        observed=observed or _observed(),
        keyring=options.pop("keyring", RING),
        now=options.pop("now", NOW + timedelta(days=1)),
        **options,
    )


def test_valid_receipt_with_observed_correspondence(receipt):
    assert _verify(receipt) == (True, [])
    assert receipt["payload"]["subject"]["fields"]["binary_sha256"] == BINARY


def test_receipt_reuse_requires_each_run_to_correspond(receipt):
    # The same receipt serves two runs only if each observes the same artifacts.
    assert _verify(receipt, observed=_observed())[0]
    assert _verify(receipt, observed=_observed(), now=NOW + timedelta(days=20))[0]
    ok, reasons = _verify(receipt, observed=_observed(binary="c" * 64))
    assert (
        not ok
        and "binary_sha256 differs from the receipt (substituted artifact)" in reasons
    )


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"observed": _observed(binary="c" * 64)}, "binary_sha256 differs"),
        ({"observed": _observed(model="d" * 64)}, "model_files_sha256 differs"),
        ({"observed": _observed(authority="claimed")}, "binary_sha256 is only claimed"),
        (
            {"observed": _observed(scope="implementation")},
            "observed subject scope differs",
        ),
    ],
)
def test_swapped_or_claimed_artifacts_are_rejected(receipt, change, reason):
    ok, reasons = _verify(receipt, **change)
    assert not ok and any(reason in r for r in reasons), reasons


def test_tampered_proof_changed_assumptions_and_wrong_policy(receipt):
    tampered = {**_load("result"), "evidence_sha256": "e" * 64}
    assert "tampered proof" in _verify(receipt, result=tampered)[1][0]
    changed = _load("obligation")
    changed["assumptions"].append({"id": "extra", "statement": "added later"})
    reasons = _verify(receipt, obligation=changed)[1]
    assert any("changed spec or assumptions" in r for r in reasons)
    stricter = _requirement(min_bound=8)
    assert any(
        "different policy" in r for r in _verify(receipt, requirement=stricter)[1]
    )


def test_signer_trust_revocation_and_tampering(receipt):
    assert _verify(receipt, revoked_keys=[KEY.key_id]) == (
        False,
        ["the receipt's signing key is revoked"],
    )
    digest = fr.receipt_digest(receipt)
    assert _verify(receipt, revoked_receipts=[digest]) == (
        False,
        ["the receipt is revoked"],
    )
    assert _verify(receipt, keyring=KeyRing({}))[1] == [
        "the receipt is signed by an unknown key"
    ]
    rotated = KeyRing({KEY.key_id: TrustedKey(KEY.key_id, "hmac-sha256", b"z" * 32)})
    assert _verify(receipt, keyring=rotated)[1] == ["the receipt signature is invalid"]
    forged = copy.deepcopy(receipt)
    forged["payload"]["subject"]["fields"]["binary_sha256"] = "c" * 64
    assert _verify(forged)[1] == ["the receipt signature is invalid"]
    bad_b64 = {**receipt, "signature": "not base64!"}
    assert _verify(bad_b64)[1] == ["the receipt signature is invalid"]
    other_alg = {**receipt, "algorithm": "ed25519"}
    assert _verify(other_alg)[1] == ["the receipt's algorithm does not match its key"]
    assert _verify({**receipt, "extra": 1})[1] == ["the receipt envelope is malformed"]
    assert _verify([])[1] == ["the receipt envelope is malformed"]


def test_freshness(receipt):
    expired = _verify(receipt, now=NOW + timedelta(days=31))
    assert not expired[0] and "expired" in expired[1][0]
    early = _verify(receipt, now=NOW - timedelta(hours=1))
    assert early[1] == ["the receipt was issued in the future"]
    assert _verify(receipt, now=NOW - timedelta(seconds=30))[0]  # within clock skew


def test_requirements_must_name_subject_fields(receipt):
    bare = _load("requirement")
    reissued = fr.issue(
        _load("obligation"),
        _load("result"),
        bare,
        _subject(),
        KEY,
        issued_at=NOW,
        valid_for=timedelta(days=30),
    )
    ok, reasons = _verify(reissued, requirement=bare)
    assert not ok and "correspondence is unproven" in reasons[0]
    missing = fr.issue(
        _load("obligation"),
        _load("result"),
        _requirement(subject_fields=["image_digest"]),
        _subject(),
        KEY,
        issued_at=NOW,
        valid_for=timedelta(days=30),
    )
    ok, reasons = _verify(
        missing, requirement=_requirement(subject_fields=["image_digest"])
    )
    assert "the receipt does not bind image_digest" in reasons
    ok, reasons = _verify(
        receipt,
        observed={
            **_observed(),
            "fields": {"binary_sha256": {"value": BINARY, "authority": "observed"}},
        },
    )
    assert "this run did not observe model_files_sha256" in reasons


def test_scope_must_meet_the_requirement():
    envelope = fr.issue(
        _load("obligation"),
        _load("result"),
        _requirement(),
        {**_subject(), "scope": "deployment"},
        KEY,
        issued_at=NOW,
        valid_for=timedelta(days=1),
    )
    reasons = _verify(envelope, observed=_observed(scope="deployment"))[1]
    assert "the receipt subject scope does not meet the requirement scope" in reasons


@pytest.mark.parametrize(
    ("subject", "match"),
    [
        (
            {"schema": "x", "scope": "model", "fields": {"binary_sha256": BINARY}},
            "metria.formal_subject.v1",
        ),
        ({**_subject(), "extra": 1}, "exactly schema"),
        ({**_subject(), "scope": "planet"}, "scope must be"),
        ({**_subject(), "fields": {}}, "known identity fields"),
        ({**_subject(), "fields": {"kernel": "x"}}, "known identity fields"),
        (_subject(binary_sha256="short"), "invalid digest"),
        (_subject(source_revision="x" * 40), "invalid digest"),
        (_subject(image_digest="b" * 64), "invalid digest"),
        (_subject(adapter={"name": "vllm"}), "adapter needs"),
    ],
)
def test_malformed_subjects_are_rejected(subject, match):
    with pytest.raises(fc.FormalContractError, match=match):
        fr.validate_subject(subject, with_authority=False)


def test_valid_identity_kinds_and_observed_authority():
    subject = _subject(
        source_revision="a" * 40,
        image_digest="sha256:" + "f" * 64,
        adapter={"name": "vllm", "version": "0.30.0"},
        compile_flags_sha256="1" * 64,
        numerics_environment_sha256="2" * 64,
    )
    assert len(fr.validate_subject(subject, with_authority=False)["fields"]) == 7
    with pytest.raises(fc.FormalContractError, match="value and authority"):
        fr.validate_subject(_subject(), with_authority=True)
    bad = _observed()
    bad["fields"]["binary_sha256"]["authority"] = "hearsay"
    with pytest.raises(fc.FormalContractError, match="observed or claimed"):
        fr.validate_subject(bad, with_authority=True)
    broken = _verify(
        fr.issue(
            _load("obligation"),
            _load("result"),
            _requirement(),
            _subject(),
            KEY,
            issued_at=NOW,
            valid_for=timedelta(days=1),
        ),
        observed=bad,
    )
    assert not broken[0] and "observed or claimed" in broken[1][-1]


def test_issue_guards():
    with pytest.raises(fc.FormalContractError, match="HMAC"):
        fr.issue(
            _load("obligation"),
            _load("result"),
            _requirement(),
            _subject(),
            TrustedKey("e", "ed25519", b"p" * 32),
            issued_at=NOW,
            valid_for=timedelta(days=1),
        )
    for valid_for in (timedelta(0), timedelta(days=400)):
        with pytest.raises(fc.FormalContractError, match="validity"):
            fr.issue(
                _load("obligation"),
                _load("result"),
                _requirement(),
                _subject(),
                KEY,
                issued_at=NOW,
                valid_for=valid_for,
            )
    with pytest.raises(fc.FormalContractError, match="subject_fields"):
        fc.validate_requirement({**_load("requirement"), "subject_fields": ["kernel"]})
    with pytest.raises(fc.FormalContractError, match="subject_fields"):
        fc.validate_requirement({**_load("requirement"), "subject_fields": []})


def test_ed25519_receipts_verify_when_cryptography_is_installed(receipt):
    crypto = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ed25519")
    from metria.evidence_envelope import canonical_bytes

    private = crypto.Ed25519PrivateKey.generate()
    public = private.public_key().public_bytes_raw()
    payload = receipt["payload"]
    envelope = {
        **receipt,
        "key_id": "ed",
        "algorithm": "ed25519",
        "signature": base64.b64encode(private.sign(canonical_bytes(payload))).decode(),
    }
    ring = KeyRing({"ed": TrustedKey("ed", "ed25519", public)})
    assert _verify(envelope, keyring=ring) == (True, [])


def test_observed_subject_from_records():
    endpoint = {
        "requested": {"model": {"files": {"tokenizer.json": "t" * 64}}},
        "observed": {
            "numerics_environment": {"OMP_NUM_THREADS": "4"},
            "collector": {
                "verified": True,
                "stable": True,
                "facts": {
                    "model.files": {"model.safetensors": "s" * 64},
                    "image.digest": "sha256:" + "f" * 64,
                },
            },
        },
    }
    subject = fr.observed_subject(endpoint, "deployment")
    fields = subject["fields"]
    assert fields["model_files_sha256"]["authority"] == "observed"  # collector wins
    assert fields["image_digest"] == {
        "value": "sha256:" + "f" * 64,
        "authority": "observed",
    }
    assert fields["numerics_environment_sha256"]["authority"] == "observed"
    fr.validate_subject(subject, with_authority=True)
    # A legacy endpoint without a verified collector has only claimed identity.
    legacy = {
        "requested": endpoint["requested"],
        "observed": {"collector": {"verified": False}},
    }
    claimed = fr.observed_subject(legacy, "deployment")
    assert claimed["fields"] == {
        "model_files_sha256": {
            "value": claimed["fields"]["model_files_sha256"]["value"],
            "authority": "claimed",
        }
    }
    with pytest.raises(fc.FormalContractError, match="no subject identity"):
        fr.observed_subject({"requested": {}, "observed": {}}, "model")


def test_legacy_claimed_identity_never_satisfies_an_observed_requirement():
    requirement = _requirement(
        scope="deployment", subject_fields=["model_files_sha256"]
    )
    obligation = {
        **_load("obligation"),
        "subject": {"scope": "deployment", "ref": "served model"},
    }
    result = {
        **_load("result"),
        "scope": "deployment",
        "obligation_sha256": fc.obligation_digest(obligation),
    }
    pins = {"tokenizer.json": "t" * 64}
    envelope = fr.issue(
        obligation,
        result,
        requirement,
        {
            "schema": fr.SUBJECT_SCHEMA,
            "scope": "deployment",
            "fields": {"model_files_sha256": fr._digest(pins)},
        },
        KEY,
        issued_at=NOW,
        valid_for=timedelta(days=1),
    )
    legacy = fr.observed_subject(
        {"requested": {"model": {"files": pins}}, "observed": {}}, "deployment"
    )
    ok, reasons = fr.verify(
        envelope,
        obligation=obligation,
        result=result,
        requirement=requirement,
        observed=legacy,
        keyring=RING,
        now=NOW,
    )
    assert not ok and reasons == ["model_files_sha256 is only claimed, not observed"]
