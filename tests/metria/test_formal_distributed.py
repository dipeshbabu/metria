"""Prefill-to-decode KV transfer ownership protocol (#289)."""

from __future__ import annotations

import functools
import io
import json
from pathlib import Path

import pytest

from metria.cli import main
from metria.formal import contracts as fc
from metria.formal import counterexample as cx
from metria.formal import distributed_model as dm

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts/formal/distributed"
EXPECTED = {
    "free_on_send": ("premature_free", ["compute(r0)", "send(r0,e0)"]),
    "no_dedup": (
        "duplicate_commit",
        [
            "compute(r0)",
            "send(r0,e0)",
            "deliver(transfer,r0,e0)",
            "send(r0,e0)",
            "deliver(transfer,r0,e0)",
        ],
    ),
    "stale_epoch_accepted": (
        "stale_commit",
        ["compute(r0)", "send(r0,e0)", "abort(r0)", "deliver(transfer,r0,e0)"],
    ),
    "ack_epoch_ignored": (
        "premature_free",
        [
            "compute(r0)",
            "send(r0,e0)",
            "deliver(transfer,r0,e0)",
            "crash(r0)",
            "deliver(ack,r0,e0)",
        ],
    ),
    "request_id_ignored": (
        "cross_request_mix",
        ["compute(r1)", "send(r1,e0)", "deliver(transfer,r1,e0)"],
    ),
    "crash_without_epoch_bump": (
        "premature_free",
        [
            "compute(r0)",
            "send(r0,e0)",
            "deliver(transfer,r0,e0)",
            "crash(r0)",
            "deliver(ack,r0,e0)",
        ],
    ),
    "no_resend": (
        "no_progress",
        ["compute(r0)", "send(r0,e0)", "drop(transfer,r0,e0)"],
    ),
}


@functools.cache
def _check(variant):
    return dm.check(variant)


def test_correct_protocol_is_safe_and_conditionally_live():
    report = _check("correct")
    assert (report["status"], report["exploration"], report["states"]) == (
        "holds",
        "complete",
        173056,
    )
    assert "failures stop" in report["assumptions"]["fairness"]
    small = dm.check("correct", dm.Bounds(requests=1, max_epoch=3, copies=1))
    assert small["status"] == "holds"


@pytest.mark.parametrize("variant", sorted(EXPECTED))
def test_faulty_variants_have_minimal_witnesses(variant):
    name, trace = EXPECTED[variant]
    report = dm.check(variant) if variant != "no_resend" else _check(variant)
    assert report["status"] == "violated" and report["violations"][0].startswith(name)
    assert report["counterexample"] == ["init", *trace]


def test_liveness_is_conditional_on_failures_stopping():
    report = _check("no_resend")
    assert report["exploration"] == "complete; conditional liveness violated"
    # With resend, the same drop is recoverable.
    stopped, found = dm.replay("correct", dm.Bounds(), EXPECTED["no_resend"][1])
    assert (stopped, found) == (None, [])
    assert dm.replay("no_resend", dm.Bounds(), EXPECTED["no_resend"][1]) == (
        None,
        ["no_progress: some request can never finish even if failures stop"],
    )


def test_network_bounds_and_replay():
    bounds = dm.Bounds(requests=1, copies=1)
    stopped, _ = dm.replay("correct", bounds, ["send(r0,e0)"])
    assert stopped.startswith("operation 0")
    # Duplicates beyond the copy bound are dropped by the network.
    state = dm.initial(bounds)
    for label in ("compute(r0)", "send(r0,e0)"):
        state = dict(dm.successors(state, "correct", bounds))[label]
    assert not any(
        label.startswith("duplicate(")
        for label, _ in dm.successors(state, "correct", bounds)
    )
    assert dm._add((("ack", 0, 0),), ("ack", 0, 0), 1) == (("ack", 0, 0),)
    full_run = [
        "compute(r0)",
        "send(r0,e0)",
        "deliver(transfer,r0,e0)",
        "deliver(ack,r0,e0)",
        "consume(r0)",
    ]
    assert dm.replay("correct", bounds, full_run) == (None, [])


def test_bounds_and_variants_are_validated():
    for bounds in (
        dm.Bounds(requests=0),
        dm.Bounds(max_epoch=4),
        dm.Bounds(copies=0),
        dm.Bounds(max_states=0),
    ):
        with pytest.raises(ValueError, match="bounds"):
            dm.check("correct", bounds)
    with pytest.raises(ValueError, match="variant"):
        dm.check("byzantine")
    assert dm.check("correct", dm.Bounds(max_states=100))["status"] == "incomplete"


def test_witnesses_replay_through_counterexamples():
    for variant in EXPECTED:
        report = _check(variant) if variant == "no_resend" else dm.check(variant)
        witness = cx.from_model_report(report, *dm.documents(report))
        assert witness["regression_id"].startswith("dist-")
        assert cx.replay(witness)["outcome"] == "reproduced_in_model"
        assert cx.replay(witness, "reference")["outcome"] == "unsupported"
    report = dm.check("stale_epoch_accepted")
    witness = cx.from_model_report(report, *dm.documents(report))
    clean = {k: v for k, v in witness.items() if k != "witness_sha256"}
    on_correct = cx._seal(
        {**clean, "origin": {**clean["origin"], "variant": "correct"}}
    )
    assert (
        cx.replay(on_correct)["outcome"] == "not_reproduced"
    )  # stale transfer dropped


def test_model_results_cannot_meet_implementation_requirements():
    obligation, result = dm.documents(_check("correct"))
    assert (result["status"], result["strength"], result["scope"]) == (
        "PROVED",
        "exhaustive",
        "model",
    )
    need = {
        "schema": "metria.formal_requirement.v1",
        "property_id": "distributed.kv_transfer_ownership",
        "property_version": "1",
        "min_strength": "exhaustive",
        "scope": "model",
        "min_trust": "trusted_solver",
    }
    assert fc.satisfies(need, obligation, result) == (True, [])
    ok, reasons = fc.satisfies({**need, "scope": "implementation"}, obligation, result)
    assert not ok and "implementation" in reasons[0]
    _, unknown = dm.documents(dm.check("correct", dm.Bounds(max_states=10)))
    assert unknown["status"] == "UNKNOWN"


def _bytes(value):
    return (fc.canonical_json(value) + "\n").encode()


@pytest.mark.parametrize("variant", dm.VARIANTS)
def test_retained_artifacts_regenerate_byte_for_byte(variant):
    report = (
        _check(variant) if variant in ("correct", "no_resend") else dm.check(variant)
    )
    obligation, result = dm.documents(report)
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
    code, output = _cli("formal", "check-distributed", "--requests", "1")
    assert code == 0 and output.startswith("correct: PROVED (complete,")
    code, output = _cli(
        "formal", "check-distributed", "--variant", "request_id_ignored"
    )
    assert code == 1 and "violated: cross_request_mix" in output
    code, output = _cli("formal", "check-distributed", "--max-states", "10", "--json")
    assert code == 3 and json.loads(output)["result"]["status"] == "UNKNOWN"
    out = tmp_path / "evidence"
    assert (
        _cli(
            "formal", "check-distributed", "--variant", "free_on_send", "--output", out
        )[0]
        == 1
    )
    assert (
        _cli(
            "formal", "check-distributed", "--variant", "free_on_send", "--output", out
        )[0]
        == 2
    )
    assert _cli("formal", "check-distributed", "--copies", "9")[0] == 2
