"""Single-worker KV-cache model check (#281)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from metria.cli import main
from metria.formal import contracts as fc
from metria.formal import kv_model as km

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts/formal/kv-cache"

EXPECTED = {
    "correct": ("holds", 25220, None),
    "broken_refcount": (
        "violated",
        993,
        [
            "init",
            "start(r0,ns0,seq0)",
            "allocate(r0,b0)",
            "append(r0,b0)",
            "start(r1,ns0,seq0)",
            "hit(r1,b0)",
        ],
    ),
    "premature_eviction": (
        "violated",
        461,
        ["init", "start(r0,ns0,seq0)", "allocate(r0,b0)", "append(r0,b0)", "evict(b0)"],
    ),
    "stale_reuse": (
        "violated",
        1995,
        [
            "init",
            "start(r0,ns0,seq0)",
            "allocate(r0,b0)",
            "append(r0,b0)",
            "begin_read(r0,b0)",
            "cancel(r0)",
            "evict(b0)",
        ],
    ),
    "incompatible_prefix": (
        "violated",
        286,
        ["init", "start(r0,ns1,seq0)", "allocate(r0,b0)", "append(r0,b0)"],
    ),
}
VIOLATION = {
    "broken_refcount": "refcount_mismatch",
    "premature_eviction": "use_after_reclaim",
    "stale_reuse": "stale_read",
    "incompatible_prefix": "incompatible_reuse",
}


@pytest.mark.parametrize("variant", sorted(EXPECTED))
def test_each_variant_has_the_expected_outcome_and_minimal_trace(variant):
    status, states, trace = EXPECTED[variant]
    report = km.check(variant)
    assert (report["status"], report["states"], report["counterexample"]) == (
        status,
        states,
        trace,
    )
    if variant in VIOLATION:
        assert report["violations"][0].startswith(VIOLATION[variant])
        assert report["exploration"] == "stopped at violation"
    else:
        assert report["exploration"] == "complete" and report["violations"] == []


def test_traces_are_minimal():
    # BFS explores by depth: no shorter trace reaches any violation.
    for variant, (_, _, trace) in EXPECTED.items():
        if trace is None:
            continue
        shorter = km.Bounds()
        assert len(trace) - 1 == _depth_of_first_violation(variant, shorter)


def _depth_of_first_violation(variant, bounds):
    frontier = {km.initial(bounds)}
    seen = set(frontier)
    depth = 0
    while frontier:
        if any(km.violations(state, variant) for state in frontier):
            return depth
        following = set()
        for state in frontier:
            for _, nxt in km.successors(state, variant, bounds):
                if nxt not in seen:
                    seen.add(nxt)
                    following.add(nxt)
        frontier = following
        depth += 1
    return None


def test_incomplete_exploration_is_never_a_proof():
    report = km.check("correct", km.Bounds(max_states=500))
    assert (
        report["status"] == "incomplete"
        and report["exploration"] == "state limit reached"
    )
    _, result = km.documents(report)
    assert result["status"] == "UNKNOWN" and result["strength"] == "none"


def test_bounds_are_validated_and_recorded():
    for bounds in (
        km.Bounds(requests=0),
        km.Bounds(blocks=5),
        km.Bounds(max_generation=0),
        km.Bounds(max_states=0),
    ):
        with pytest.raises(ValueError, match="bounds"):
            km.check("correct", bounds)
    with pytest.raises(ValueError, match="variant"):
        km.check("optimistic")
    report = km.check("premature_eviction", km.Bounds(requests=1, blocks=1))
    assert report["bounds"]["requests"] == 1 and report["bounds"]["blocks"] == 1


def test_single_request_single_block_model_also_holds():
    report = km.check("correct", km.Bounds(requests=1, blocks=1, max_generation=2))
    assert report["status"] == "holds"


def _state(blocks, requests):
    return tuple(blocks), tuple(requests)


def test_each_invariant_detects_its_violation():
    sealed = km.Block(True, True, 1, 0, 1, 1, (0, ("a",)))
    holder = km.Request("active", 0, 0, (0,), None)
    assert km.violations(_state([sealed], [holder]), "correct") == []
    cases = {
        "invalid_address": _state([sealed], [holder._replace(held=(3,))]),
        "use_after_reclaim": _state([sealed._replace(allocated=False)], [holder]),
        "refcount_mismatch": _state([sealed._replace(refcount=2)], [holder]),
        "mutable_shared_block": _state(
            [sealed._replace(sealed=False, refcount=2)], [holder, holder]
        ),
        "reclaimed_while_live": _state(
            [km.Block(False, False, 0, 1, 1, 1, None)],
            [km.Request("idle", 0, -1, (), None)],
        ),
        "stale_read": _state(
            [sealed._replace(incarnation=2)], [holder._replace(reading=(0, 1))]
        ),
        "incompatible_reuse": _state([sealed._replace(key=(1, ("a",)))], [holder]),
    }
    for name, state in cases.items():
        assert any(v.startswith(name) for v in km.violations(state, "correct")), name


def test_documents_are_model_scope_and_bound_to_the_report():
    report = km.check("correct")
    obligation, result = km.documents(report)
    assert (
        obligation["subject"]["scope"] == "model"
        and obligation["domain"]["kind"] == "finite_state"
    )
    assert (result["status"], result["strength"], result["scope"]) == (
        "PROVED",
        "exhaustive",
        "model",
    )
    model_requirement = {
        "schema": "metria.formal_requirement.v1",
        "property_id": "kv_cache.single_worker_safety",
        "property_version": "1",
        "min_strength": "exhaustive",
        "scope": "model",
        "min_trust": "trusted_solver",
    }
    assert fc.satisfies(model_requirement, obligation, result) == (True, [])
    # A model-level result is never an implementation-level proof.
    implementation = {**model_requirement, "scope": "implementation"}
    ok, reasons = fc.satisfies(implementation, obligation, result)
    assert not ok and "required implementation scope" in reasons[0]
    broken_obligation, broken = km.documents(km.check("stale_reuse"))
    assert broken["status"] == "COUNTEREXAMPLE" and "counterexample_sha256" in broken
    assert not fc.satisfies(model_requirement, broken_obligation, broken)[0]


@pytest.mark.parametrize("variant", sorted(EXPECTED))
def test_retained_artifacts_regenerate_byte_for_byte(variant):
    report = km.check(variant)
    obligation, result = km.documents(report)
    for name, value in (
        ("obligation.json", obligation),
        ("result.json", result),
        ("report.json", report),
    ):
        expected = (fc.canonical_json(value) + "\n").encode()
        assert (ARTIFACTS / variant / name).read_bytes() == expected, (variant, name)


def _cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = main([str(a) for a in argv], stdout=out, stderr=err)
    return code, out.getvalue() + err.getvalue()


def test_cli(tmp_path):
    code, output = _cli("formal", "check-kv-cache")
    assert code == 0 and "PROVED (complete, 25220 states)" in output
    code, output = _cli("formal", "check-kv-cache", "--variant", "premature_eviction")
    assert code == 1 and "counterexample: init -> start(r0,ns0,seq0)" in output
    code, output = _cli("formal", "check-kv-cache", "--max-states", "100", "--json")
    assert code == 3 and json.loads(output)["result"]["status"] == "UNKNOWN"
    out = tmp_path / "evidence"
    assert _cli("formal", "check-kv-cache", "--output", out)[0] == 0
    assert {p.name for p in out.iterdir()} == {
        "obligation.json",
        "result.json",
        "report.json",
    }
    assert _cli("formal", "check-kv-cache", "--output", out)[0] == 2
    assert _cli("formal", "check-kv-cache", "--blocks", "9")[0] == 2
