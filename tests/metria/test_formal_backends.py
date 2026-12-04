"""SMT-LIB2 backend: query subset, outcome mapping, witnesses, limits (#277)."""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import pytest

from metria.cli import main
from metria.formal import contracts as fc
from metria.formal.backends import BACKENDS, smtlib

ROOT = Path(__file__).resolve().parents[2]
FAKE = [sys.executable, str(Path(__file__).with_name("formal_fake_solver.py"))]
OBLIGATION = json.loads((ROOT / "examples/formal/obligation.json").read_text())
QUERY = """(set-logic QF_LIA)
(set-option :produce-models true)
(declare-const x Int)
; the negated property: x is out of range
(assert (> x 5))
(check-sat)
(get-model)
"""
ASSUMPTIONS = "(declare-const x Int)\n(assert (>= x 0))\n(check-sat)\n"


def _verify(
    tmp_path,
    query=QUERY,
    *,
    version="4.13.0",
    command=FAKE,
    obligation=OBLIGATION,
    **options,
):
    workdir = tmp_path / f"run{len(list(tmp_path.iterdir()))}"
    workdir.mkdir()
    result, record = smtlib.verify(
        obligation,
        query,
        profile="z3",
        command=command,
        pinned_version=version,
        workdir=workdir,
        **options,
    )
    return fc.validate_result(result), record, workdir


def test_registry_is_explicit():
    assert BACKENDS == {"smtlib": smtlib}


@pytest.mark.parametrize(
    ("query", "match"),
    [
        (
            '(include "other.smt2")\n(check-sat)',
            "'include' is not in the supported subset",
        ),
        ('(set-option :regular-output-channel "x")\n(check-sat)', "option"),
        ("(eval (+ 1 2))\n(check-sat)", "'eval'"),
        ("(assert true)", "exactly one check-sat"),
        ("(check-sat)\n(check-sat)", "exactly one check-sat"),
        ("(get-model)\n(check-sat)", "must follow"),
        ("(assert (> x 1)\n(check-sat)", "unbalanced"),
        ("(check-sat))", "unbalanced"),
        ("hello (check-sat)", "outside a command"),
        ('(assert "unterminated)\n(check-sat)', "unterminated"),
        ("", "exactly one check-sat"),
    ],
)
def test_query_subset_is_enforced(query, match):
    with pytest.raises(smtlib.QueryError, match=match):
        smtlib.validate_query(query)


def test_query_tokenizer_handles_strings_symbols_and_comments():
    query = (
        '(set-info :source "a ""quoted"" (paren) string")\n'
        "(declare-const |odd name ( | Int) ; comment with (check-sat)\n"
        "(check-sat)\n"
    )
    assert smtlib.validate_query(query) == ["set-info", "declare-const", "check-sat"]
    with pytest.raises(smtlib.QueryError, match="size bound"):
        smtlib.validate_query("(check-sat)" + " " * smtlib.MAX_QUERY_BYTES)


def test_unsat_proves_the_property_at_the_obligation_scope(tmp_path):
    result, record, workdir = _verify(tmp_path, assumptions_text=ASSUMPTIONS)
    # The example's domain is bounded (6), so UNSAT is a bounded pass.
    assert (result["status"], result["strength"], result["bound"]) == (
        "BOUNDED_PASS",
        "bounded",
        6,
    )
    assert result["scope"] == "model" and result["trust"] == "trusted_solver"
    assert result["assumption_witness"] == {"status": "unsatisfiable"}
    assert (
        record["query"]["outcome"] == "unsat" and record["solver_version"] == "4.13.0"
    )
    assert record["query_sha256"] == smtlib._digest(QUERY)
    assert (workdir / "query.smt2").read_bytes() == QUERY.encode()
    assert result["evidence_sha256"] == smtlib._digest(fc.canonical_json(record))


def test_assumption_witness_polarity(tmp_path):
    sat = _verify(tmp_path, assumptions_text=ASSUMPTIONS + "; fake:sat\n")[0]
    assert sat["assumption_witness"]["status"] == "satisfiable"
    unsat = _verify(tmp_path, assumptions_text=ASSUMPTIONS)[0]
    assert unsat["assumption_witness"] == {"status": "unsatisfiable"}
    none = _verify(tmp_path)[0]
    assert none["assumption_witness"] == {"status": "unknown"}
    justified = _verify(tmp_path, justification="x ranges over reachable states")[0]
    assert justified["assumption_witness"]["status"] == "justified"


@pytest.mark.parametrize(
    ("kind", "status", "strength"),
    [
        ("unbounded", "PROVED", "theorem"),
        ("finite_state", "PROVED", "exhaustive"),
        ("enumerated", "PROVED", "exhaustive"),
    ],
)
def test_domain_sets_the_strength_of_an_unsat(tmp_path, kind, status, strength):
    obligation = {**OBLIGATION, "domain": {"kind": kind, "description": "all states"}}
    result = _verify(tmp_path, obligation=obligation)[0]
    assert (result["status"], result["strength"]) == (status, strength)


def test_sat_is_a_counterexample_with_retained_model(tmp_path):
    result, record, workdir = _verify(tmp_path, QUERY + "; fake:sat\n")
    assert result["status"] == "COUNTEREXAMPLE" and result["strength"] == "none"
    model = (workdir / "countermodel.txt").read_bytes()
    assert b"define-fun x" in model
    assert result["counterexample_sha256"] == smtlib._digest(model)
    query = (workdir / "query.smt2").read_bytes()
    assert record["query_sha256"] == smtlib._digest(query)


@pytest.mark.parametrize(
    ("marker", "status", "reason"),
    [
        ("unknown", "UNKNOWN", "solver_unknown"),
        ("timeout", "UNKNOWN", "timeout"),
        ("error", "ERROR", "solver_error"),
        ("exit3", "ERROR", "exit_3"),
        ("garbage", "ERROR", "invalid_output"),
        ("huge", "ERROR", "output_exceeded"),
    ],
)
def test_failure_outcomes_are_labelled(tmp_path, marker, status, reason):
    result, record, _ = _verify(tmp_path, QUERY + f"; fake:{marker}\n")
    assert result["status"] == status
    assert record["query"]["reason"] == reason


def test_hard_timeout_kills_the_solver(tmp_path):
    started = time.monotonic()
    result, record, _ = _verify(tmp_path, QUERY + "; fake:hang\n", timeout_s=1)
    assert time.monotonic() - started < 30
    assert result["status"] == "UNKNOWN"
    assert (
        record["query"]["timed_out"] is True and record["query"]["reason"] == "timeout"
    )


def test_missing_solver_and_version_mismatch_are_unsupported(tmp_path):
    missing = _verify(tmp_path, command=[str(tmp_path / "no-such-z3")])
    assert (
        missing[0]["status"] == "UNSUPPORTED"
        and missing[1]["query"]["reason"] == "missing"
    )
    assert missing[0]["backend"]["version"] == "unavailable"
    mismatch = _verify(tmp_path, version="4.12.0")
    assert mismatch[0]["status"] == "UNSUPPORTED"
    assert mismatch[1]["query"]["reason"] == "version_mismatch"
    assert mismatch[1]["query"]["found_version"] == "4.13.0"


def test_limits_are_validated_and_recorded_honestly(tmp_path):
    for options in ({"timeout_s": 0}, {"timeout_s": 100_000}, {"memory_mb": 1}):
        with pytest.raises(smtlib.QueryError):
            _verify(tmp_path, **options)
    with pytest.raises(smtlib.QueryError, match="unknown solver profile"):
        smtlib.verify(
            OBLIGATION,
            QUERY,
            profile="yices",
            command=FAKE,
            pinned_version="1",
            workdir=tmp_path,
        )
    _, record, _ = _verify(tmp_path, memory_mb=512)
    assert record["limits"] == {
        "time_s": 60,
        "memory_mb": 512,
        "memory_enforced": True,
        "network_isolated": False,
    }


def test_profiles_build_the_documented_arguments(tmp_path):
    query = tmp_path / "q.smt2"
    assert smtlib.PROFILES["z3"].arguments(query, 30, 256) == [
        "-smt2",
        "-T:30",
        "-memory:256",
        str(query),
    ]
    assert smtlib.PROFILES["cvc5"].arguments(query, 30, None) == [
        "--lang=smt2",
        "--tlimit=30000",
        str(query),
    ]


def test_results_feed_requirement_checks(tmp_path):
    requirement = json.loads((ROOT / "examples/formal/requirement.json").read_text())
    ok_result = _verify(tmp_path, assumptions_text=ASSUMPTIONS + "; fake:sat\n")[0]
    assert fc.satisfies(requirement, OBLIGATION, ok_result) == (True, [])
    vacuous = _verify(tmp_path, assumptions_text=ASSUMPTIONS)[0]
    ok, reasons = fc.satisfies(requirement, OBLIGATION, vacuous)
    assert not ok and "may be vacuous" in reasons[0]
    counter = _verify(tmp_path, QUERY + "; fake:sat\n")[0]
    assert not fc.satisfies(requirement, OBLIGATION, counter)[0]


def test_inspect_reports_missing_and_available(monkeypatch):
    monkeypatch.setattr(
        smtlib,
        "solver_version",
        lambda command, profile: "4.13.0" if command[0] == "z3ok" else None,
    )
    rows = {row["profile"]: row for row in smtlib.inspect({"z3": "z3ok", "cvc5": None})}
    assert rows["z3"]["status"] == "available" and rows["z3"]["version"] == "4.13.0"
    assert rows["z3"]["independent_checker"] is False
    assert rows["cvc5"]["status"] in {"missing", "unreadable"}


def _cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = main([str(a) for a in argv], stdout=out, stderr=err)
    return code, out.getvalue() + err.getvalue()


def test_cli_verify_writes_evidence_and_never_overwrites(tmp_path, monkeypatch):
    query = tmp_path / "q.smt2"
    query.write_text(QUERY)
    monkeypatch.setattr(
        smtlib,
        "verify",
        lambda *a, **k: _real_verify(*a, **{**k, "command": FAKE}),
    )
    out = tmp_path / "evidence"
    args = (
        "formal",
        "verify",
        "--obligation",
        ROOT / "examples/formal/obligation.json",
        "--query",
        query,
        "--profile",
        "z3",
        "--solver",
        "z3",
        "--solver-version",
        "4.13.0",
        "--assumption-justification",
        "illustrative",
        "--output",
        out,
    )
    code, output = _cli(*args)
    assert code == 0 and "BOUNDED_PASS (solver)" in output
    assert {p.name for p in out.iterdir()} == {
        "query.smt2",
        "solver-output.txt",
        "result.json",
        "execution.json",
    }
    fc.validate_result(json.loads((out / "result.json").read_text()))
    code, output = _cli(*args)
    assert code == 2 and "already exists" in output
    code, output = _cli("formal", "inspect", "--json")
    assert code == 0 and "backends" in json.loads(output)


_real_verify = smtlib.verify
