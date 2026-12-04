"""Replayable formal counterexamples (#283)."""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path

import pytest

from metria import diagnosis as dg
from metria.cli import main
from metria.formal import contracts as fc
from metria.formal import counterexample as cx
from metria.formal import kv_model as km
from metria.formal import kv_reference as kr

from .test_baseline import _bundle

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts/formal/counterexamples"
TRACES = ROOT / "artifacts/formal/kv-trace/traces"
CROSS = [
    "start(r0,ns1,seq0)",
    "allocate(r0,b0)",
    "append(r0,b0)",
    "start(r1,ns0,seq0)",
    "hit(r1,b0)",
]


def _model_witness(variant):
    report = km.check(variant)
    return cx.from_model_report(report, *km.documents(report))


def _trace(name):
    return json.loads((TRACES / f"{name}.json").read_text(encoding="utf-8"))


def _reseal(witness, **changes):
    edited = {k: v for k, v in witness.items() if k != "witness_sha256"}
    edited.update(changes)
    return cx._seal(edited)


# --- witnesses ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("variant", "runtime"),
    [
        ("broken_refcount", "reproduced_in_runtime"),
        ("premature_eviction", "reproduced_in_runtime"),
        ("stale_reuse", "reproduced_in_runtime"),
        ("incompatible_prefix", "not_reproduced"),  # not observable in one namespace
    ],
)
def test_model_witnesses_replay_in_both_harnesses(variant, runtime):
    witness = _model_witness(variant)
    assert witness["regression_id"] == _model_witness(variant)["regression_id"]
    assert cx.replay(witness)["outcome"] == "reproduced_in_model"
    assert cx.replay(witness, "reference")["outcome"] == "not_reproduced"
    faulty = cx.replay(witness, "reference", cx.FAULT_FOR_VARIANT[variant])
    assert faulty["outcome"] == runtime
    assert faulty["runtime"]["fault"] == cx.FAULT_FOR_VARIANT[variant]


def test_explicit_operations_reach_the_cross_namespace_fault():
    witness = cx.from_model_operations("incompatible_prefix", CROSS)
    assert witness["violated"] == "incompatible_reuse"
    assert (
        cx.replay(witness, "reference", "ignore_namespace")["outcome"]
        == "reproduced_in_runtime"
    )
    correct = cx.replay(witness, "reference")
    assert (
        correct["outcome"] == "inconclusive" and "chose allocate" in correct["reason"]
    )
    with pytest.raises(cx.CounterexampleError, match="no counterexample"):
        cx.from_model_operations("correct", CROSS)
    with pytest.raises(cx.CounterexampleError, match="do not violate"):
        cx.from_model_operations("incompatible_prefix", ["start(r0,ns0,seq0)"])
    with pytest.raises(cx.CounterexampleError, match="operations"):
        cx.from_model_operations("incompatible_prefix", [])


def test_witnesses_need_a_matching_counterexample_result():
    report = km.check("correct")
    with pytest.raises(cx.CounterexampleError, match="no counterexample"):
        cx.from_model_report(report, *km.documents(report))
    broken = km.check("stale_reuse")
    obligation, result = km.documents(km.check("premature_eviction"))
    with pytest.raises(cx.CounterexampleError, match="not a counterexample for this"):
        cx.from_model_report(broken, km.documents(broken)[0], result)
    with pytest.raises(cx.CounterexampleError, match="not a counterexample"):
        cx.from_trace(_trace("reference"))


def test_trace_witnesses_are_redacted():
    trace = _trace("fault-ignore_namespace")
    secret = "system: the password is hunter2"
    for event in trace["events"]:
        if "prefix" in event:
            event["prefix"] = secret + event["prefix"]
        if "namespace" in event:
            event["namespace"] = "tenant-acme-" + event["namespace"]
    witness = cx.from_trace(trace)
    text = json.dumps(witness)
    assert "hunter2" not in text and "acme" not in text and "blk-" not in text
    assert witness["operations"][0] == {
        "namespace": "ns0",
        "op": "start",
        "request": "r0",
        "seq": 0,
    }
    assert cx.replay(witness)["outcome"] == "reproduced_in_model"


def test_tampered_malformed_and_mismatched_witnesses_are_rejected(monkeypatch):
    witness = _model_witness("premature_eviction")
    tampered = copy.deepcopy(witness)
    tampered["operations"][-1] = "evict(b1)"
    cases = [
        (tampered, "tampered"),
        (dict(witness, regression_id="kv-0000"), "tampered"),
        (dict(witness, schema="x"), "schema"),
        (dict(witness, extra=1), "fields"),
        ({k: v for k, v in witness.items() if k != "violated"}, "fields"),
        (dict(witness, operations=[]), "non-empty"),
        (dict(witness, origin={"kind": "smt"}), "origin"),
        (dict(witness, origin="kv_model"), "origin"),
        (dict(witness, initial_state="warm"), "initial state"),
        (dict(witness, symbolic_values={"x": 1}), "symbolic"),
    ]
    for value, match in cases:
        with pytest.raises(cx.CounterexampleError, match=match):
            cx.replay(value)
    monkeypatch.setattr(cx, "MAX_OPERATIONS", 3)
    with pytest.raises(cx.CounterexampleError, match="limit"):
        cx.validate_witness(witness)


def test_subject_and_obligation_must_match():
    witness = _model_witness("stale_reuse")
    obligation, _ = km.documents(km.check("stale_reuse"))
    assert cx.replay(witness, obligation=obligation)["outcome"] == "reproduced_in_model"
    other, _ = km.documents(km.check("premature_eviction"))
    with pytest.raises(cx.CounterexampleError, match="different obligation"):
        cx.replay(witness, obligation=other)
    moved = dict(obligation, subject={"scope": "model", "ref": "elsewhere"})
    with pytest.raises(cx.CounterexampleError, match="different obligation"):
        cx.replay(witness, obligation=moved)
    with pytest.raises(cx.CounterexampleError, match="harness"):
        cx.replay(witness, harness="gpu")
    with pytest.raises(cx.CounterexampleError, match="fault"):
        cx.replay(witness, harness="reference", fault="cosmic")


# --- harness outcomes -----------------------------------------------------------


def test_model_harness_non_reproduction():
    witness = _model_witness("premature_eviction")
    disabled = _reseal(witness, operations=["evict(b0)"])
    report = cx.replay(disabled)
    assert report["outcome"] == "not_reproduced" and "not enabled" in report["reason"]
    clean = _reseal(witness, operations=witness["operations"][:2])
    assert cx.replay(clean)["reason"] == "the final state violates nothing"
    assert cx.replay(disabled, "reference")["outcome"] == "inconclusive"
    for bounds in ({"requests": 9, "blocks": 2, "max_generation": 2}, {}):
        with pytest.raises(cx.CounterexampleError, match="bounds"):
            cx.replay(_reseal(witness, bounds=bounds))
    trace_witness = cx.from_trace(_trace("stale-reference"))
    other = _reseal(trace_witness, violated="refcount_mismatch")
    assert cx.replay(other)["outcome"] == "not_reproduced"


def _runtime(events):
    # The runtime gets one block per distinct witness block.
    witness = cx.from_trace(_trace("stale-reference"))
    witness = _reseal(witness, operations=cx._with_seq(events))
    return cx._replay_reference(witness, "none")


START = {"op": "start", "request": "r0", "namespace": "ns0"}
ALLOC = {"op": "allocate", "request": "r0", "block": "b0"}
APPEND = {"op": "append", "request": "r0", "block": "b0", "prefix": "p0"}


@pytest.mark.parametrize(
    ("events", "reason"),
    [
        ([START, ALLOC], "seals on allocation"),
        ([ALLOC, APPEND], "was not started"),
        ([START, {"op": "begin_read", "request": "r0", "block": "b0"}], "never placed"),
        (
            [START, ALLOC, APPEND, {"op": "end_read", "request": "r0", "block": "b0"}],
            "no read in flight",
        ),
        ([{"op": "complete", "request": "r0"}], "holds nothing"),
        (
            [
                START,
                ALLOC,
                APPEND,
                {**ALLOC, "block": "b1"},
                {**APPEND, "block": "b1", "prefix": "p1"},
                {"op": "begin_read", "request": "r0", "block": "b0"},
            ],
            "newest block",
        ),
        (
            [
                START,
                ALLOC,
                APPEND,
                {"op": "start", "request": "r1", "namespace": "ns0"},
                {**ALLOC, "request": "r1", "block": "b1"},
                {**APPEND, "request": "r1", "block": "b1", "prefix": "p0"},
            ],
            "chose hit",
        ),
        (
            [
                START,
                ALLOC,
                APPEND,
                {"op": "start", "request": "r1", "namespace": "ns0"},
                {**ALLOC, "request": "r1"},
                {**APPEND, "request": "r1", "prefix": "p1"},
                {"op": "evict", "block": "b9"},  # a second runtime block; never reached
            ],
            "two runtime blocks",
        ),
        (
            [
                START,
                ALLOC,
                APPEND,
                {**ALLOC, "block": "b1"},
                {**APPEND, "block": "b1", "prefix": "p1"},
                ALLOC,
                {**APPEND, "prefix": "p2"},
            ],
            "no free block",
        ),
    ],
)
def test_runtime_replay_refuses_to_guess(events, reason):
    report = _runtime(events)
    assert report["outcome"] == "inconclusive" and reason in report["reason"], report


def test_unqualified_runtime_profiles_are_unsupported():
    witness = cx.from_trace(_trace("stale-reference"))
    staged = _reseal(
        witness, origin={**witness["origin"], "profile": "vllm-v1-block-pool"}
    )
    report = cx.replay(staged, "reference")
    assert report["outcome"] == "unsupported"
    assert report["evidence"]["inferred"] == [
        "nothing about the runtime follows from this replay"
    ]


# --- minimization ---------------------------------------------------------------


def test_ddmin_is_deterministic_and_one_minimal():
    items = list(range(12))
    kept, checks, exhausted = cx._ddmin(items, lambda c: 3 in c and 7 in c, 500)
    assert (kept, exhausted) == ([3, 7], False) and checks > 0
    assert cx._ddmin(items, lambda c: 3 in c, 1)[2] is True
    assert cx._ddmin([5], lambda c: True, 10) == ([5], 0, False)


def test_minimization_preserves_the_violation_and_optionally_the_runtime():
    witness = cx.from_trace(_trace("fault-evict_referenced"))
    small, stats = cx.minimize(witness)
    assert (stats["before"], stats["after"], stats["budget_exhausted"]) == (
        91,
        10,
        False,
    )
    assert cx.replay(small)["outcome"] == "reproduced_in_model"
    assert small["operations"][0]["request"] == "r0" and small["bounds"] == {
        "events": 10
    }
    runtime, stats = cx.minimize(witness, preserve_fault="evict_referenced")
    assert stats["after"] == 19
    assert (
        cx.replay(runtime, "reference", "evict_referenced")["outcome"]
        == "reproduced_in_runtime"
    )
    partial, stats = cx.minimize(witness, budget=3)
    assert (
        stats["budget_exhausted"]
        and cx.replay(partial)["outcome"] == "reproduced_in_model"
    )
    with pytest.raises(cx.CounterexampleError, match="budget"):
        cx.minimize(witness, budget=0)
    with pytest.raises(cx.CounterexampleError, match="fault"):
        cx.minimize(witness, preserve_fault="meteor")
    with pytest.raises(cx.CounterexampleError, match="runtime"):
        cx.minimize(witness, preserve_fault="skip_ref_increment")
    broken = _reseal(witness, violated="refcount_mismatch")
    with pytest.raises(cx.CounterexampleError, match="does not reproduce"):
        cx.minimize(broken)


def test_model_minimization_keeps_bfs_minimal_witnesses():
    for variant in ("broken_refcount", "premature_eviction", "stale_reuse"):
        witness = _model_witness(variant)
        small, stats = cx.minimize(witness)
        assert small == witness and stats["after"] == stats["before"]


# --- diagnosis -------------------------------------------------------------------


def test_findings_keep_model_and_runtime_evidence_apart():
    witness = _model_witness("stale_reuse")
    runtime = dg.formal_finding(cx.replay(witness, "reference", "release_during_read"))
    assert runtime["status"] == "observed" and runtime["competing_explanations"] == []
    for report in (
        cx.replay(witness),
        cx.replay(witness, "reference"),
        cx.replay(cx.from_model_operations("incompatible_prefix", CROSS), "reference"),
    ):
        finding = dg.formal_finding(report)
        assert finding["status"] == "unresolved" and finding["competing_explanations"]
        assert finding["id"].startswith(f"formal.{report['regression_id']}")


def test_diagnose_includes_formal_replays(tmp_path):
    bundle = _bundle(tmp_path, synthetic=True)[0]
    replay = tmp_path / "replay.json"
    replay.write_text(
        json.dumps(cx.replay(_model_witness("stale_reuse"))), encoding="utf-8"
    )
    code, output = _cli("diagnose", bundle, "--formal-replay", replay, "--json")
    assert code == 0
    findings = json.loads(output)["findings"]
    assert (
        findings[-1]["status"] == "unresolved"
        and "stale_read" in findings[-1]["summary"]
    )
    wrong = tmp_path / "wrong.json"
    wrong.write_text('{"schema": "x"}', encoding="utf-8")
    assert _cli("diagnose", bundle, "--formal-replay", wrong)[0] == 2


# --- retained artifacts and CLI ----------------------------------------------------

_WITNESSES = {
    "model-broken_refcount": ("model", "broken_refcount", None, "skip_ref_increment"),
    "model-premature_eviction": (
        "model",
        "premature_eviction",
        None,
        "evict_referenced",
    ),
    "model-stale_reuse": ("model", "stale_reuse", None, "release_during_read"),
    "model-incompatible_prefix": (
        "model",
        "incompatible_prefix",
        None,
        "ignore_namespace",
    ),
    "model-incompatible_prefix-cross-namespace": (
        "ops",
        "incompatible_prefix",
        "ignore_namespace",
        "ignore_namespace",
    ),
    "trace-evict_referenced": (
        "trace",
        "fault-evict_referenced",
        "evict_referenced",
        "evict_referenced",
    ),
    "trace-stale_reference": ("trace", "stale-reference", None, None),
}


def _build(name):
    kind, source, preserve, _ = _WITNESSES[name]
    if kind == "model":
        witness = _model_witness(source)
    elif kind == "ops":
        witness = cx.from_model_operations(source, CROSS)
    else:
        witness = cx.from_trace(_trace(source))
    return cx.minimize(witness, preserve_fault=preserve)[0]


def _bytes(value):
    return (fc.canonical_json(value) + "\n").encode()


@pytest.mark.parametrize("name", sorted(_WITNESSES))
def test_retained_witnesses_and_replays_regenerate_byte_for_byte(name):
    witness = _build(name)
    assert (ARTIFACTS / "witnesses" / f"{name}.json").read_bytes() == _bytes(witness)
    fault = _WITNESSES[name][3]
    expected = {
        "model.json": cx.replay(witness),
        "reference-correct.json": cx.replay(witness, "reference"),
    }
    if fault:
        expected[f"reference-{fault}.json"] = cx.replay(witness, "reference", fault)
    folder = ARTIFACTS / "replays" / name
    assert sorted(p.name for p in folder.iterdir()) == sorted(expected)
    for file, report in expected.items():
        assert (folder / file).read_bytes() == _bytes(report), (name, file)


def _cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = main([str(a) for a in argv], stdout=out, stderr=err)
    return code, out.getvalue() + err.getvalue()


def test_cli(tmp_path):
    out = tmp_path / "w.json"
    assert (
        _cli("formal", "witness", "--from-model", "stale_reuse", "--output", out)[0]
        == 2
    )
    assert not out.exists()
    code, output = _cli(
        "formal",
        "witness",
        "--from-model",
        "stale_reuse",
        "--reviewed",
        "--minimize",
        "--output",
        out,
    )
    assert code == 0 and "minimized 6 -> 6" in output and "kv-" in output
    assert (
        _cli(
            "formal",
            "witness",
            "--from-model",
            "stale_reuse",
            "--reviewed",
            "--output",
            out,
        )[0]
        == 2
    )
    ops = tmp_path / "ops.json"
    code, output = _cli(
        "formal",
        "witness",
        "--from-model",
        "incompatible_prefix",
        "--operations",
        ";".join(CROSS),
        "--reviewed",
        "--output",
        ops,
    )
    assert code == 0 and "5 operations" in output
    tiny = tmp_path / "tiny.json"
    code, output = _cli(
        "formal",
        "witness",
        "--from-trace",
        TRACES / "fault-evict_referenced.json",
        "--reviewed",
        "--minimize",
        "--budget",
        "2",
        "--output",
        tiny,
    )
    assert code == 0 and "budget exhausted" in output
    assert _cli("formal", "replay", out)[0] == 0
    assert _cli("formal", "replay", out, "--harness", "reference")[0] == 1
    assert _cli("formal", "replay", ops, "--harness", "reference")[0] == 3
    code, output = _cli(
        "formal",
        "replay",
        out,
        "--harness",
        "reference",
        "--fault",
        "release_during_read",
    )
    assert code == 0 and "violated: release_during_read" in output
    # A CI regression test: the correct build must not reproduce the witness.
    assert (
        _cli(
            "formal",
            "replay",
            out,
            "--harness",
            "reference",
            "--expect",
            "not_reproduced",
        )[0]
        == 0
    )
    assert _cli("formal", "replay", out, "--expect", "not_reproduced")[0] == 1
    assert _cli("formal", "replay", out, "--expect", "maybe")[0] == 2
    code, output = _cli("formal", "replay", out, "--json")
    assert code == 0 and json.loads(output)["schema"] == cx.REPLAY_SCHEMA
    report = tmp_path / "r.json"
    assert _cli("formal", "replay", out, "--output", report)[0] == 0
    assert _cli("formal", "replay", out, "--output", report)[0] == 2
    obligation = tmp_path / "o.json"
    obligation.write_text(
        json.dumps(km.documents(km.check("correct"))[0]), encoding="utf-8"
    )
    assert _cli("formal", "replay", out, "--obligation", obligation)[0] == 2
    assert kr.FAULTS[0] == "none"
