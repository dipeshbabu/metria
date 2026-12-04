"""Formal obligation/result/requirement contracts (#276)."""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path

import pytest

from metria.cli import main
from metria.formal import contracts as fc

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples/formal"


def _load(name):
    return json.loads((EXAMPLE / f"{name}.json").read_text(encoding="utf-8"))


@pytest.fixture
def docs():
    return _load("requirement"), _load("obligation"), _load("result")


def _bound(result, obligation):
    result["obligation_sha256"] = fc.obligation_digest(obligation)
    return result


def test_example_round_trips_and_is_satisfied(docs):
    requirement, obligation, result = docs
    for validator, document in (
        (fc.validate_requirement, requirement),
        (fc.validate_obligation, obligation),
        (fc.validate_result, result),
    ):
        normalized = validator(document)
        assert validator(json.loads(fc.canonical_json(normalized))) == normalized
    assert fc.satisfies(requirement, obligation, result) == (True, [])


def test_spec_digest_pins_the_specification_file(docs):
    import hashlib

    _, obligation, _ = docs
    spec = (EXAMPLE / "prefix-isolation.spec.md").read_bytes()
    assert obligation["spec_sha256"] == hashlib.sha256(spec).hexdigest()


@pytest.mark.parametrize(
    "status", ["COUNTEREXAMPLE", "UNKNOWN", "UNSUPPORTED", "ERROR"]
)
def test_non_passing_statuses_never_satisfy(docs, status):
    requirement, obligation, result = docs
    result = {**result, "status": status, "strength": "none"}
    result.pop("bound")
    if status == "COUNTEREXAMPLE":
        result["counterexample_sha256"] = "c" * 64
    ok, reasons = fc.satisfies(requirement, obligation, result)
    assert not ok and f"the result is {status}" in reasons


def test_bounded_results_cannot_meet_stronger_or_deeper_requirements(docs):
    requirement, obligation, result = docs
    stronger = {**requirement, "min_strength": "exhaustive"}
    stronger.pop("min_bound")
    ok, reasons = fc.satisfies(stronger, obligation, result)
    assert not ok and "cannot meet a exhaustive requirement" in reasons[0]
    deeper = {**requirement, "min_bound": 10}
    ok, reasons = fc.satisfies(deeper, obligation, result)
    assert reasons == ["bound 6 is below the required 10"]


def test_proved_results_meet_weaker_requirements(docs):
    requirement, obligation, result = docs
    proved = {**result, "status": "PROVED", "strength": "theorem"}
    proved.pop("bound")
    assert fc.satisfies(requirement, obligation, proved) == (True, [])


def test_scope_must_match_exactly(docs):
    requirement, obligation, result = docs
    implementation = {**requirement, "scope": "implementation"}
    ok, reasons = fc.satisfies(implementation, obligation, result)
    assert not ok and "required implementation scope" in reasons[0]
    lying = {**result, "scope": "implementation"}
    ok, reasons = fc.satisfies(implementation, obligation, lying)
    assert not ok, "a model-level subject cannot be relabelled by the result"


def test_trust_and_vacuity_are_enforced(docs):
    requirement, obligation, result = docs
    unchecked = {**result, "trust": "unchecked"}
    assert (
        "trust unchecked is below"
        in fc.satisfies(requirement, obligation, unchecked)[1][0]
    )
    certificate = {**requirement, "min_trust": "checked_certificate"}
    assert not fc.satisfies(certificate, obligation, result)[0]
    for status in ("unsatisfiable", "unknown"):
        vacuous = {**result, "assumption_witness": {"status": status}}
        ok, reasons = fc.satisfies(requirement, obligation, vacuous)
        assert not ok and "may be vacuous" in reasons[0]
    witnessed = {
        **result,
        "assumption_witness": {"status": "satisfiable", "digest": "a" * 64},
    }
    assert fc.satisfies(requirement, obligation, witnessed)[0]


def test_results_bind_to_the_exact_obligation(docs):
    requirement, obligation, result = docs
    edited = copy.deepcopy(obligation)
    edited["assumptions"].append({"id": "extra", "statement": "an added assumption"})
    ok, reasons = fc.satisfies(requirement, edited, result)
    assert "bound to a different obligation" in reasons[0]
    assert fc.satisfies(requirement, edited, _bound(copy.deepcopy(result), edited))[0]
    other_property = {**requirement, "property_id": "kv_cache.other"}
    assert (
        "different property" in fc.satisfies(other_property, obligation, result)[1][0]
    )


def test_unbounded_domains_reject_bounded_results(docs):
    requirement, obligation, result = docs
    unbounded = copy.deepcopy(obligation)
    unbounded["domain"] = {"kind": "unbounded", "description": "all request sequences"}
    ok, reasons = fc.satisfies(
        requirement, unbounded, _bound(copy.deepcopy(result), unbounded)
    )
    assert "cannot cover an unbounded domain" in reasons[-1]


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda o: o.update(schema="metria.formal_obligation.v2"), "not supported"),
        (lambda o: o.update(schema="other"), "schema must be"),
        (lambda o: o.pop("domain"), "missing: domain"),
        (lambda o: o.update(extra=1), "unknown fields: extra"),
        (lambda o: o.update(obligation_id="Bad ID"), "lowercase identifier"),
        (lambda o: o.update(property_version="v1"), "version"),
        (lambda o: o.update(spec_sha256="A" * 64), "SHA-256"),
        (lambda o: o["subject"].update(scope="universe"), "scope must be one of"),
        (lambda o: o["subject"].update(ref=" "), "nonempty text"),
        (
            lambda o: o["assumptions"].append(dict(o["assumptions"][0])),
            "repeats assumption",
        ),
        (lambda o: o["assumptions"].append({"id": "x"}), "missing: statement"),
        (lambda o: o.update(assumptions="none"), "list"),
        (lambda o: o["domain"].update(kind="infinite"), "kind must be one of"),
        (lambda o: o["domain"].update(bound=0), "positive integer"),
        (lambda o: o["domain"].update(bound=True), "positive integer"),
        (
            lambda o: o.update(
                domain={"kind": "finite_state", "description": "x", "bound": 3}
            ),
            "only to bounded",
        ),
        (lambda o: o.update(subject=[]), "must be an object"),
    ],
)
def test_malformed_obligations_are_rejected(docs, mutate, match):
    obligation = copy.deepcopy(docs[1])
    mutate(obligation)
    with pytest.raises(fc.FormalContractError, match=match):
        fc.validate_obligation(obligation)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda r: r.update(status="NOT_REQUIRED"), "trusted policy decision"),
        (lambda r: r.update(status="PASSED"), "status must be one of"),
        (
            lambda r: r.update(strength="theorem"),
            "inconsistent with status BOUNDED_PASS",
        ),
        (lambda r: r.update(status="PROVED"), "inconsistent with status PROVED"),
        (lambda r: r.pop("bound"), "bound must be a positive integer"),
        (lambda r: r.update(trust="verified"), "trust must be one of"),
        (lambda r: r.update(evidence_sha256="x"), "SHA-256"),
        (lambda r: r.update(counterexample_sha256="c" * 64), "only to COUNTEREXAMPLE"),
        (lambda r: r.update(assumption_witness={"status": "satisfiable"}), "digest"),
        (
            lambda r: r.update(assumption_witness={"status": "justified"}),
            "justification",
        ),
        (lambda r: r.update(limits={"time_s": 0}), "positive integer"),
        (lambda r: r.update(limits={"gpu": 1}), "unknown fields"),
        (lambda r: r["backend"].pop("version"), "missing: version"),
    ],
)
def test_malformed_results_are_rejected(docs, mutate, match):
    result = copy.deepcopy(docs[2])
    mutate(result)
    with pytest.raises(fc.FormalContractError, match=match):
        fc.validate_result(result)


def test_counterexamples_need_a_trace_and_limits_round_trip(docs):
    result = {**docs[2], "status": "COUNTEREXAMPLE", "strength": "none"}
    result.pop("bound")
    with pytest.raises(fc.FormalContractError, match="replayable trace"):
        fc.validate_result(result)
    result["counterexample_sha256"] = "c" * 64
    result["limits"] = {"time_s": 30, "memory_mb": 512}
    assert fc.validate_result(result)["limits"] == {"time_s": 30, "memory_mb": 512}
    finite = {**docs[2], "strength": "exhaustive"}
    with pytest.raises(fc.FormalContractError):
        fc.validate_result(finite)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda q: q.pop("min_bound"), "min_bound must be a positive integer"),
        (lambda q: q.update(min_strength="exhaustive"), "only to bounded"),
        (lambda q: q.update(min_trust="unchecked"), "min_trust must be one of"),
        (lambda q: q.update(scope="any"), "scope must be one of"),
        (lambda q: q.update(schema="metria.formal_requirement.v9"), "not supported"),
    ],
)
def test_malformed_requirements_are_rejected(docs, mutate, match):
    requirement = copy.deepcopy(docs[0])
    mutate(requirement)
    with pytest.raises(fc.FormalContractError, match=match):
        fc.validate_requirement(requirement)


@pytest.mark.parametrize(
    "text",
    ['{"a": 1, "a": 2}', '{"a": NaN}', '{"a": Infinity}', "{", "[" * 100000],
)
def test_strict_parsing(text):
    with pytest.raises(fc.FormalContractError):
        fc.load_document(text)


def test_projection_is_deterministic(docs):
    requirement, obligation, result = docs
    entries = [
        (fc.validate_obligation(obligation), fc.validate_result(result), True, []),
        (
            {**fc.validate_obligation(obligation), "obligation_id": "a.first"},
            fc.validate_result(result),
            False,
            ["bound 6 is below the required 10"],
        ),
    ]
    text = fc.project(entries)
    assert text == fc.project(list(reversed(entries)))
    assert text.index("a.first") < text.index("kv.prefix-isolation")
    assert "no: bound 6 is below the required 10" in text


def _cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = main([str(a) for a in argv], stdout=out, stderr=err)
    return code, out.getvalue() + err.getvalue()


def test_cli(tmp_path):
    code, output = _cli("formal", "validate", EXAMPLE / "obligation.json")
    assert code == 0 and fc.obligation_digest(_load("obligation")) in output
    assert _cli("formal", "validate", EXAMPLE / "result.json")[0] == 0
    args = (
        "formal",
        "check",
        "--requirement",
        EXAMPLE / "requirement.json",
        "--obligation",
        EXAMPLE / "obligation.json",
        "--result",
        EXAMPLE / "result.json",
    )
    code, output = _cli(*args, "--json")
    assert code == 0 and json.loads(output) == {"satisfied": True, "reasons": []}
    deeper = {**_load("requirement"), "min_bound": 10}
    path = tmp_path / "deeper.json"
    path.write_text(json.dumps(deeper))
    code, output = _cli(
        "formal",
        "check",
        "--requirement",
        path,
        "--obligation",
        EXAMPLE / "obligation.json",
        "--result",
        EXAMPLE / "result.json",
    )
    assert code == 1 and "bound 6 is below the required 10" in output
    unknown = tmp_path / "unknown.json"
    unknown.write_text('{"schema": "other"}')
    code, output = _cli("formal", "validate", unknown)
    assert code == 2 and "unknown formal document schema" in output
    duplicate = tmp_path / "dup.json"
    duplicate.write_text('{"schema": "x", "schema": "y"}')
    assert _cli("formal", "validate", duplicate)[0] == 2


def test_empirical_verdicts_are_untouched():
    # Formal contracts are a separate namespace; the empirical schema is unchanged.
    from metria.verification_schema import VERIFICATION_SCHEMA

    assert VERIFICATION_SCHEMA == "metria.verification.v1"
    assert "PROVED" not in json.dumps(VERIFICATION_SCHEMA)
