"""KV-cache runtime-to-specification trace conformance (#282)."""

from __future__ import annotations

import copy
import io
import json
import random
import re
from pathlib import Path

import pytest

from metria.cli import main
from metria.formal import contracts as fc
from metria.formal import kv_model as km
from metria.formal import kv_reference as kr
from metria.formal import kv_trace as kt

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts/formal/kv-trace"
FAULT_VIOLATION = {
    "skip_ref_increment": "refcount_mismatch",
    "evict_referenced": "reclaimed_while_live",
    "release_during_read": "release_during_read",
    "ignore_namespace": "incompatible_reuse",
    "reuse_generation": "generation_not_bumped",
}


def _doc(events, profile="metria-reference-v1", complete=True, dropped=0):
    return {
        "schema": kt.TRACE_SCHEMA,
        "runtime": {
            "engine": "test",
            "version": "1",
            "profile": profile,
            "instrumentation": "test",
        },
        "capture": {"complete": complete, "dropped_events": dropped},
        "events": [{"seq": i, **e} for i, e in enumerate(events)],
    }


BASE = [
    {"op": "start", "request": "A", "namespace": "base"},
    {"op": "allocate", "request": "A", "block": 7, "refcount": 1, "generation": 1},
    {"op": "append", "request": "A", "block": 7, "prefix": "a", "refcount": 1},
    {"op": "start", "request": "B", "namespace": "base"},
    {"op": "hit", "request": "B", "block": 7, "prefix": "a", "refcount": 2},
    {"op": "begin_read", "request": "B", "block": 7, "generation": 1},
    {"op": "end_read", "request": "B", "block": 7},
    {"op": "complete", "request": "A"},
    {"op": "complete", "request": "B"},
    {"op": "evict", "block": 7, "generation": 1},
]


# --- correspondence with the #281 model -------------------------------------

_LABEL = re.compile(r"(\w+)\(([^)]*)\)")


def _event(label, before, after):
    op, raw = _LABEL.fullmatch(label).groups()
    args = {
        a[0] if a[0] in "rb" else a[:2]: int(re.sub(r"\D", "", a))
        for a in raw.split(",")
    }
    event = {"op": op}
    if "r" in args:
        event["request"] = f"r{args['r']}"
    if "b" in args:
        index = args["b"]
        event["block"] = f"b{index}"
        block = after[0][index]
    if op == "start":
        event["namespace"] = f"ns{args['ns']}"
    elif op in ("append", "hit"):
        request = before[1][args["r"]]
        position = len(request.held) - (1 if op == "append" else 0)
        tokens = km.SEQUENCES[request.sequence][: position + 1]
        event.update(prefix="/".join(tokens), refcount=block.refcount)
    if op in ("allocate", "hit", "begin_read", "evict"):
        event["generation"] = block.generation
    if op == "allocate":
        event["refcount"] = block.refcount
    return event


def _model_trace(labels, variant, bounds=None):
    bounds = bounds or km.Bounds()
    state, events = km.initial(bounds), []
    for label in labels:
        following = dict(km.successors(state, variant, bounds))[label]
        events.append(_event(label, state, following))
        state = following
    return _doc(events)


def test_every_random_walk_of_the_correct_model_conforms():
    rng = random.Random(7)
    bounds = km.Bounds(requests=3, blocks=3, max_generation=3)
    for _ in range(300):
        state, labels = km.initial(bounds), []
        for _ in range(rng.randint(1, 40)):
            options = list(km.successors(state, "correct", bounds))
            if not options:
                break
            label, state = rng.choice(options)
            labels.append(label)
        report = kt.check_trace(_model_trace(labels, "correct", bounds))
        assert report["status"] == "conforms", (labels, report["violations"])


@pytest.mark.parametrize(
    "variant", ["broken_refcount", "premature_eviction", "stale_reuse"]
)
def test_each_faulty_model_counterexample_is_rejected(variant):
    labels = km.check(variant)["counterexample"][1:]
    report = kt.check_trace(_model_trace(labels, variant))
    assert report["status"] == "counterexample"


def test_incompatible_prefix_is_rejected_at_the_cross_namespace_hit():
    labels = [
        "start(r0,ns1,seq0)",
        "allocate(r0,b0)",
        "append(r0,b0)",
        "start(r1,ns0,seq0)",
        "hit(r1,b0)",
    ]
    report = kt.check_trace(_model_trace(labels, "incompatible_prefix"))
    assert report["violations"][0].startswith("incompatible_reuse: hit(r1,b0)")
    with pytest.raises(KeyError):  # the correct model never enables that hit
        _model_trace(labels, "correct")


# --- the reference allocator ------------------------------------------------


@pytest.mark.parametrize("seed", range(6))
def test_reference_allocator_conforms_and_every_fault_is_detected(seed):
    assert kt.check_trace(kr.run_workload(seed, 250))["status"] == "conforms"
    for fault, name in FAULT_VIOLATION.items():
        report = kt.check_trace(kr.run_workload(seed, 250, fault=fault))
        assert report["status"] == "counterexample", fault
        assert report["violations"][0].startswith(name), (fault, report["violations"])


def test_event_loss_makes_any_trace_incomplete():
    for drop_every in (2, 17, 60):
        report = kt.check_trace(kr.run_workload(3, 250, drop_every=drop_every))
        assert report["status"] == "incomplete"
        assert not report["completeness"]["complete"]
    lossy_fault = kr.run_workload(0, 250, fault="evict_referenced", drop_every=30)
    assert kt.check_trace(lossy_fault)["status"] == "incomplete"


def test_reference_allocator_arguments_and_overhead():
    with pytest.raises(ValueError, match="fault"):
        kr.run_workload(fault="gamma_ray")
    for bad in ({"steps": 0}, {"blocks": 0}, {"drop_every": -1}):
        with pytest.raises(ValueError, match="steps"):
            kr.run_workload(**bad)
    assert kr.run_workload(1, 50, record=False)["events"] == []
    assert kr.run_workload(4, 120) == kr.run_workload(4, 120)
    cost = kr.measure_overhead(steps=100, repeats=1)
    assert cost["events"] > 0 and cost["recorded_s"] > 0
    tight = kt.check_trace(kr.run_workload(2, 400, blocks=1))
    assert tight["status"] == "conforms"


# --- replay rules -----------------------------------------------------------


def _violation(events):
    return kt.check_trace(_doc(events))["violations"]


def test_handwritten_traces_and_normalization():
    report = kt.check_trace(_doc(BASE))
    assert report["status"] == "conforms" and report["replayed"] == 10
    shuffled = _doc(BASE)
    shuffled["events"].reverse()
    assert kt.check_trace(shuffled)["status"] == "conforms"
    assert kt.check_trace(shuffled)["trace_sha256"] == report["trace_sha256"]


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (
            lambda e: e.insert(1, {"op": "start", "request": "A", "namespace": "x"}),
            "transition_not_enabled: start(r0)",
        ),
        (
            lambda e: e.__setitem__(1, {**e[1], "request": "Z"}),
            "transition_not_enabled: allocate(r1,b0)",
        ),
        (
            lambda e: e.insert(2, {"op": "allocate", "request": "A", "block": 8}),
            "transition_not_enabled: allocate(r0,b1) before",
        ),
        (
            lambda e: e.insert(4, {"op": "allocate", "request": "B", "block": 7}),
            "double_allocation",
        ),
        (
            lambda e: e.__setitem__(2, {**e[2], "block": 9}),
            "transition_not_enabled: append(r0,b1)",
        ),
        (
            lambda e: e.insert(
                3, {"op": "append", "request": "A", "block": 7, "prefix": "a"}
            ),
            "mutable_shared_block: append(r0,b0) writes a sealed block",
        ),
        (
            lambda e: e.insert(
                2, {"op": "hit", "request": "A", "block": 7, "prefix": "a"}
            ),
            "transition_not_enabled: hit(r0,b0) before",
        ),
        (
            lambda e: e.__setitem__(4, {**e[4], "block": 3}),
            "use_after_reclaim: hit(r1,b1)",
        ),
        (
            lambda e: e.insert(
                5, {"op": "hit", "request": "B", "block": 7, "prefix": "a"}
            ),
            "transition_not_enabled: hit(r1,b0) already",
        ),
        (lambda e: e.__setitem__(4, {**e[4], "prefix": "b"}), "incompatible_reuse"),
        (
            lambda e: e.insert(6, {"op": "begin_read", "request": "B", "block": 7}),
            "transition_not_enabled: begin_read(r1,b0) while a read",
        ),
        (
            lambda e: e.__setitem__(6, {**e[6], "block": 8}),
            "transition_not_enabled: end_read(r1,b1)",
        ),
        (
            lambda e: e.__setitem__(5, {**e[5], "generation": 4}),
            "stale_read: begin_read(r1,b0) sees generation 4",
        ),
        (lambda e: e.__setitem__(4, {**e[4], "refcount": 1}), "refcount_mismatch"),
        (
            lambda e: e.insert(6, {"op": "complete", "request": "B"}),
            "release_during_read",
        ),
        (
            lambda e: e.__setitem__(9, {**e[9], "block": 5}),
            "transition_not_enabled: evict(b1)",
        ),
        (
            lambda e: e.insert(8, {"op": "evict", "block": 7}),
            "reclaimed_while_live: evict(b0) with refcount 1",
        ),
        (
            lambda e: e.insert(6, {"op": "evict", "block": 7}),
            "reclaimed_while_live: evict(b0) with refcount 2, pins 1",
        ),
        (
            lambda e: e.append({"op": "begin_read", "request": "B", "block": 7}),
            "stale_read: begin_read(r1,b0) after",
        ),
        (
            lambda e: e.insert(5, {"op": "begin_read", "request": "B", "block": 9}),
            "stale_read: begin_read(r1,b1) reads a block",
        ),
    ],
)
def test_each_replay_rule(mutate, expected):
    events = copy.deepcopy(BASE)
    mutate(events)
    found = _violation(events)
    assert found and found[0].startswith(expected), found


def test_sharing_an_unsealed_block_is_rejected():
    events = copy.deepcopy(BASE[:2]) + [
        {"op": "start", "request": "B", "namespace": "base"},
        {"op": "hit", "request": "B", "block": 7, "prefix": "a"},
    ]
    assert _violation(events)[0].startswith("mutable_shared_block: hit(r1,b0)")


def test_reallocation_must_bump_the_generation_and_reads_see_the_current_one():
    events = copy.deepcopy(BASE) + [
        {"op": "start", "request": "C", "namespace": "base"},
        {"op": "allocate", "request": "C", "block": 7, "generation": 1},
    ]
    assert _violation(events)[0].startswith("generation_not_bumped")
    events[-1]["generation"] = 2
    events.append({"op": "begin_read", "request": "C", "block": 7, "generation": 2})
    assert _violation(events) == []


def test_preempted_requests_restart_and_end_read_after_reuse_is_stale():
    events = copy.deepcopy(BASE[:3]) + [
        {"op": "preempt", "request": "A"},
        {"op": "start", "request": "A", "namespace": "base"},
        {"op": "hit", "request": "A", "block": 7, "prefix": "a", "refcount": 1},
    ]
    assert _violation(events) == []
    state = kt._State()
    state.blocks["x"] = kt._Block(allocated=True, sealed=True, incarnation=2)
    state.requests["r"] = kt._Request("active", "base", reading=("x", 1))
    with pytest.raises(kt._Violation, match="stale_read"):
        kt._end_read(state, {"request": "r", "block": "x"}, "end_read")


def test_invariants_over_unbounded_identifiers():
    state = kt._State()
    assert kt.invariants(state) == []
    state.blocks["x"] = kt._Block(allocated=False, pins=1)
    state.blocks["y"] = kt._Block(allocated=True, sealed=False, refcount=2)
    state.blocks["z"] = kt._Block(
        allocated=True, sealed=True, refcount=1, key=("n", "q")
    )
    state.requests["r"] = kt._Request(
        "active", "n", held=["x", "z"], keys=[None, ("n", "p")]
    )
    found = kt.invariants(state)
    for name in (
        "use_after_reclaim: r holds freed x",
        "incompatible_reuse: r position 1 uses z",
        "refcount_mismatch: y",
        "mutable_shared_block: y",
        "reclaimed_while_live: x",
    ):
        assert any(v.startswith(name) for v in found), (name, found)


# --- completeness, profiles and validation ----------------------------------


def test_incomplete_and_unsupported_traces_never_pass():
    assert kt.check_trace(_doc(BASE, complete=False))["status"] == "incomplete"
    assert kt.check_trace(_doc(BASE, dropped=1))["status"] == "incomplete"
    gap = _doc(BASE)
    del gap["events"][3]
    assert kt.check_trace(gap)["completeness"]["reasons"] == [
        "1 sequence numbers missing"
    ]
    late = _doc(BASE)
    for e in late["events"]:
        e["seq"] += 5
    assert kt.check_trace(late)["status"] == "incomplete"
    assert kt.check_trace(_doc([]))["completeness"]["reasons"] == ["no events"]
    for profile in ("vllm-v1-block-pool", "made-up"):
        report = kt.check_trace(_doc(BASE, profile=profile))
        assert report["status"] == "unsupported"
    assert kt.check_trace(_doc(BASE, profile="made-up"))["profile_status"] == "unknown"


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda d: d.update(schema="x"), "schema"),
        (lambda d: d.update(extra=1), "unknown fields"),
        (lambda d: d["runtime"].pop("engine"), "runtime"),
        (lambda d: d["runtime"].update(engine=""), "runtime.engine"),
        (lambda d: d["capture"].update(complete="yes"), "capture.complete"),
        (lambda d: d["capture"].pop("dropped_events"), "capture must"),
        (lambda d: d["capture"].update(dropped_events=-1), "dropped_events"),
        (lambda d: d.update(events={}), "events must"),
        (lambda d: d["events"].append(3), "must be an object"),
        (lambda d: d["events"][0].update(op="teleport"), "op must"),
        (lambda d: d["events"][0].update(colour="red"), "unknown fields"),
        (lambda d: d["events"][0].pop("namespace"), "missing namespace"),
        (lambda d: d["events"][0].update(seq=-1), "seq"),
        (lambda d: d["events"][0].update(request=True), "identifier"),
        (lambda d: d["events"][0].update(request=""), "identifier"),
        (lambda d: d["events"][0].update(request=-3), "identifier"),
        (lambda d: d["events"][2].update(prefix=""), "prefix"),
        (lambda d: d["events"][1].update(refcount="1"), "refcount must be an integer"),
        (lambda d: d["events"][1].update(seq=0), "duplicate"),
    ],
)
def test_malformed_traces_are_rejected(mutate, match):
    doc = _doc(BASE)
    mutate(doc)
    with pytest.raises(kt.TraceError, match=match):
        kt.check_trace(doc)


def test_faulty_engines_may_record_negative_counts():
    events = copy.deepcopy(BASE)
    events[4]["refcount"] = -1
    assert _violation(events)[0].startswith("refcount_mismatch")


# --- formal documents ---------------------------------------------------------


def _requirement(scope, strength="bounded"):
    bound = {"min_bound": 1} if strength == "bounded" else {}
    return {
        **bound,
        "schema": "metria.formal_requirement.v1",
        "property_id": "kv_cache.trace_conformance",
        "property_version": "1",
        "min_strength": strength,
        "scope": scope,
        "min_trust": "trusted_solver",
    }


def test_documents_are_operation_scoped_and_never_refinement_claims():
    report = kt.check_trace(_doc(BASE))
    obligation, result = kt.documents(report)
    assert (result["status"], result["strength"], result["bound"]) == (
        "BOUNDED_PASS",
        "bounded",
        10,
    )
    assert obligation["subject"]["scope"] == "operation"
    assert report["trace_sha256"] in obligation["subject"]["ref"]
    assert fc.satisfies(_requirement("operation"), obligation, result) == (True, [])
    assert not fc.satisfies(_requirement("implementation"), obligation, result)[0]
    assert not fc.satisfies(
        _requirement("operation", "exhaustive"), obligation, result
    )[0]
    # The model-scope proof (#281) cannot stand in for runtime evidence.
    model_obligation, model_result = km.documents(km.check("correct"))
    model_need = {
        **_requirement("operation"),
        "property_id": "kv_cache.single_worker_safety",
    }
    assert not fc.satisfies(model_need, model_obligation, model_result)[0]


def test_non_passing_documents():
    expected = {
        "counterexample": (
            "COUNTEREXAMPLE",
            _doc(BASE[:4] + [{**BASE[4], "prefix": "z"}]),
        ),
        "incomplete": ("UNKNOWN", _doc(BASE, complete=False)),
        "unsupported": ("UNSUPPORTED", _doc(BASE, profile="vllm-v1-block-pool")),
    }
    for status, (formal, doc) in expected.items():
        report = kt.check_trace(doc)
        assert report["status"] == status
        obligation, result = kt.documents(report)
        assert result["status"] == formal and result["strength"] == "none"
        assert ("counterexample_sha256" in result) == (formal == "COUNTEREXAMPLE")
        assert not fc.satisfies(_requirement("operation"), obligation, result)[0]
    empty_obligation, _ = kt.documents(kt.check_trace(_doc([])))
    assert empty_obligation["domain"]["bound"] == 1


# --- retained artifacts and CLI -----------------------------------------------

_RECORDED = {
    "reference": {},
    "dropped-events": {"drop_every": 40},
    **{f"fault-{fault}": {"fault": fault} for fault in FAULT_VIOLATION},
}


@pytest.mark.parametrize("name", sorted(_RECORDED))
def test_recorded_traces_regenerate_byte_for_byte(name):
    trace = kr.run_workload(0, 200, **_RECORDED[name])
    expected = (fc.canonical_json(trace) + "\n").encode()
    assert (ARTIFACTS / "traces" / f"{name}.json").read_bytes() == expected


def test_retained_checks_regenerate_byte_for_byte():
    traces = sorted((ARTIFACTS / "traces").glob("*.json"))
    assert len(traces) == 14
    for path in traces:
        report = kt.check_trace(json.loads(path.read_text(encoding="utf-8")))
        obligation, result = kt.documents(report)
        for name, value in (
            ("obligation.json", obligation),
            ("result.json", result),
            ("report.json", report),
        ):
            expected = (fc.canonical_json(value) + "\n").encode()
            assert (ARTIFACTS / "checks" / path.stem / name).read_bytes() == expected, (
                path.stem,
                name,
            )


def _cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = main([str(a) for a in argv], stdout=out, stderr=err)
    return code, out.getvalue() + err.getvalue()


def test_cli(tmp_path):
    traces = ARTIFACTS / "traces"
    code, output = _cli("formal", "check-kv-trace", traces / "reference.json")
    assert code == 0 and "conforms: BOUNDED_PASS (249 of 249" in output
    code, output = _cli("formal", "check-kv-trace", traces / "stale-reference.json")
    assert code == 1 and "violated: stale_read" in output
    code, output = _cli("formal", "check-kv-trace", traces / "missing-event.json")
    assert code == 3 and "incomplete: 1 sequence numbers missing" in output
    code, output = _cli(
        "formal", "check-kv-trace", traces / "unqualified-vllm-profile.json", "--json"
    )
    assert code == 3 and json.loads(output)["result"]["status"] == "UNSUPPORTED"
    out = tmp_path / "evidence"
    assert (
        _cli("formal", "check-kv-trace", traces / "reference.json", "--output", out)[0]
        == 0
    )
    assert sorted(p.name for p in out.iterdir()) == [
        "obligation.json",
        "report.json",
        "result.json",
    ]
    assert (
        _cli("formal", "check-kv-trace", traces / "reference.json", "--output", out)[0]
        == 2
    )
    bad = tmp_path / "bad.json"
    bad.write_text('{"schema": "nope"}', encoding="utf-8")
    assert _cli("formal", "check-kv-trace", bad)[0] == 2
    recorded = tmp_path / "t" / "trace.json"
    code, output = _cli(
        "formal", "record-kv-trace", "--steps", "60", "--overhead", "--output", recorded
    )
    assert code == 0 and "ns/event" in output
    assert (
        kt.check_trace(json.loads(recorded.read_text(encoding="utf-8")))["status"]
        == "conforms"
    )
    assert _cli("formal", "record-kv-trace", "--output", recorded)[0] == 2
    assert (
        _cli(
            "formal", "record-kv-trace", "--fault", "x", "--output", tmp_path / "x.json"
        )[0]
        == 2
    )
