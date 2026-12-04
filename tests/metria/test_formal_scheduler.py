"""Single-worker scheduling and request lifecycle model check (#288)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from metria.cli import main
from metria.formal import contracts as fc
from metria.formal import counterexample as cx
from metria.formal import scheduler_model as sm

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts/formal/scheduler"
EXPECTED = {
    "duplicate_completion": (
        "duplicate_terminal",
        [
            "admit(r0)",
            "schedule(r0)",
            "prefill(r0)",
            "decode(r0)",
            "decode(r0)",
            "complete(r0)",
            "complete(r0)",
        ],
    ),
    "cancel_race": (
        "execution_after_cancel",
        [
            "admit(r0)",
            "cancel(r0)",
            "schedule(r0)",
            "prefill(r0)",
            "decode(r0)",
            "ack_cancel(r0)",
            "decode(r0)",
        ],
    ),
    "token_misassociation": (
        "token_misassociation",
        [
            "admit(r0)",
            "schedule(r0)",
            "admit(r1)",
            "schedule(r1)",
            "prefill(r1)",
            "decode(r1)",
        ],
    ),
    "resource_leak": (
        "blocks_held_while_cancelled",
        ["admit(r0)", "cancel(r0)", "schedule(r0)", "ack_cancel(r0)"],
    ),
    "use_after_free": (
        "use_after_free",
        ["admit(r0)", "schedule(r0)", "prefill(r0)", "preempt(r0)"],
    ),
}


def test_correct_model_holds_with_documented_state_space():
    report = sm.check()
    assert (report["status"], report["exploration"], report["states"]) == (
        "holds",
        "complete",
        44676,
    )
    assert "not checked" in report["fairness"]
    for bounds, states in (
        (sm.Bounds(requests=2, blocks=2), 1452),
        (sm.Bounds(requests=1, blocks=1, batch=1, length=3), None),
        (sm.Bounds(requests=2, blocks=1, length=3), 640),
    ):
        found = sm.check("correct", bounds)
        assert found["status"] == "holds", bounds
        if states:
            assert found["states"] == states


@pytest.mark.parametrize("variant", sorted(EXPECTED))
def test_faulty_variants_have_minimal_witnesses(variant):
    name, trace = EXPECTED[variant]
    report = sm.check(variant)
    assert report["status"] == "violated" and report["violations"][0].startswith(name)
    assert report["counterexample"] == ["init", *trace]


def test_traces_are_minimal():
    for variant, (_, trace) in EXPECTED.items():
        bounds = sm.Bounds()
        frontier, seen, depth = {sm.initial(bounds)}, set(), 0
        while frontier:
            if any(sm._problems(state, variant, bounds) for state in frontier):
                break
            seen |= frontier
            frontier = {
                n for s in frontier for _, n in sm.successors(s, variant, bounds)
            } - seen
            depth += 1
        assert depth == len(trace), variant


def test_invariants_and_deadlock_detection():
    bounds = sm.Bounds(requests=2, blocks=2)
    fresh = sm.Req("new", 0, (), False, 0, 0, 0, 0)
    running = sm.Req("decode", 1, (0,), False, 0, 0, 0, 1)
    assert sm.violations(((running, fresh), (0, -1)), bounds) == []
    cases = {
        "duplicate_terminal": (
            (fresh._replace(status="completed", terminal_events=2), fresh),
            (-1, -1),
        ),
        "execution_after_cancel": (
            (
                fresh._replace(status="cancelled", after_ack=1, tokens=1, received=1),
                fresh,
            ),
            (-1, -1),
        ),
        "token_misassociation": ((running._replace(received=0), fresh), (0, -1)),
        "length_exceeded": ((running._replace(tokens=3, received=3), fresh), (0, -1)),
        "use_after_free": ((running, fresh), (-1, -1)),
        "blocks_held_while_queued": (
            (running._replace(status="queued"), fresh),
            (0, -1),
        ),
        "resource_leak": ((fresh, fresh), (1, -1)),
        "batch_exceeded": ((running, running._replace(blocks=(1,))), (0, 1)),
    }
    tight = sm.Bounds(requests=2, blocks=2, batch=1)
    for name, state in cases.items():
        assert any(v.startswith(name) for v in sm.violations(state, tight)), name
    # A decoding request that needs a block nobody can free, with preemption disabled.
    starving = ((running._replace(tokens=2, received=2, blocks=(0,)), fresh), (0, 1))
    assert not sm.stuck(starving, "correct", bounds)  # preempt and fail remain enabled
    assert not sm.stuck(sm.initial(bounds), "correct", bounds)


def test_bounds_and_variants_are_validated():
    for bounds in (
        sm.Bounds(requests=0),
        sm.Bounds(blocks=5),
        sm.Bounds(batch=0),
        sm.Bounds(length=4),
        sm.Bounds(max_states=0),
    ):
        with pytest.raises(ValueError, match="bounds"):
            sm.check("correct", bounds)
    with pytest.raises(ValueError, match="variant"):
        sm.check("eventually")
    assert sm.check("correct", sm.Bounds(max_states=50))["status"] == "incomplete"


def test_replay_and_counterexample_witnesses():
    bounds = sm.Bounds()
    assert sm.replay("correct", bounds, ["schedule(r0)"])[0].startswith("operation 0")
    for variant, (name, trace) in EXPECTED.items():
        assert sm.replay(variant, bounds, trace) == (
            None,
            sm.check(variant)["violations"],
        )
        report = sm.check(variant)
        witness = cx.from_model_report(report, *sm.documents(report))
        assert (
            witness["regression_id"].startswith("sched-")
            and witness["violated"] == name
        )
        assert cx.replay(witness)["outcome"] == "reproduced_in_model"
        native = cx.replay(witness, "reference")
        assert native["outcome"] == "unsupported" and "staged" in native["reason"]
        assert cx.minimize(witness)[1]["after"] == len(trace)
    report = sm.check("cancel_race")
    witness = cx.from_model_report(report, *sm.documents(report))
    clean = {k: v for k, v in witness.items() if k != "witness_sha256"}
    on_correct = cx._seal(
        {**clean, "origin": {**clean["origin"], "variant": "correct"}}
    )
    assert (
        cx.replay(on_correct)["outcome"] == "not_reproduced"
    )  # the correct scheduler refuses
    benign = cx._seal({**clean, "operations": clean["operations"][:3]})
    assert cx.replay(benign)["reason"] == "the final state violates nothing"
    broken = cx._seal({**clean, "bounds": {"requests": 9}})
    with pytest.raises(cx.CounterexampleError, match="bounds"):
        cx.replay(broken)


def test_documents():
    obligation, result = sm.documents(sm.check())
    assert (result["status"], result["strength"], result["scope"]) == (
        "PROVED",
        "exhaustive",
        "model",
    )
    need = {
        "schema": "metria.formal_requirement.v1",
        "property_id": "scheduler.single_worker_safety",
        "property_version": "1",
        "min_strength": "exhaustive",
        "scope": "model",
        "min_trust": "trusted_solver",
    }
    assert fc.satisfies(need, obligation, result) == (True, [])
    assert not fc.satisfies({**need, "scope": "implementation"}, obligation, result)[0]
    _, unknown = sm.documents(sm.check("correct", sm.Bounds(max_states=10)))
    assert unknown["status"] == "UNKNOWN"
    _, counter = sm.documents(sm.check("use_after_free"))
    assert counter["status"] == "COUNTEREXAMPLE" and "counterexample_sha256" in counter


def _bytes(value):
    return (fc.canonical_json(value) + "\n").encode()


@pytest.mark.parametrize("variant", sm.VARIANTS)
def test_retained_artifacts_regenerate_byte_for_byte(variant):
    report = sm.check(variant)
    obligation, result = sm.documents(report)
    expected = {
        "obligation.json": obligation,
        "result.json": result,
        "report.json": report,
    }
    if variant != "correct":
        witness = cx.from_model_report(report, obligation, result)
        expected["witness.json"] = witness
        expected["replay-model.json"] = cx.replay(witness)
        expected["replay-reference.json"] = cx.replay(witness, "reference")
    folder = ARTIFACTS / variant
    assert sorted(p.name for p in folder.iterdir()) == sorted(expected)
    for name, value in expected.items():
        assert (folder / name).read_bytes() == _bytes(value), (variant, name)


def _cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = main([str(a) for a in argv], stdout=out, stderr=err)
    return code, out.getvalue() + err.getvalue()


def test_cli(tmp_path):
    code, output = _cli("formal", "check-scheduler", "--requests", "2", "--blocks", "2")
    assert code == 0 and "PROVED (complete, 1452 states)" in output
    code, output = _cli("formal", "check-scheduler", "--variant", "cancel_race")
    assert code == 1 and "violated: execution_after_cancel" in output
    code, output = _cli("formal", "check-scheduler", "--max-states", "10", "--json")
    assert code == 3 and json.loads(output)["result"]["status"] == "UNKNOWN"
    out = tmp_path / "evidence"
    assert (
        _cli(
            "formal", "check-scheduler", "--variant", "resource_leak", "--output", out
        )[0]
        == 1
    )
    assert _cli("formal", "check-scheduler", "--output", out)[0] == 2
    assert _cli("formal", "check-scheduler", "--blocks", "9")[0] == 2
