"""Offline diagnosis: findings with evidence and competing explanations (#249)."""

from __future__ import annotations

import io
import json

from metria_tests.test_baseline import _bundle

from metria import diagnosis as dg
from metria.cli import main


def _manifest(**analyses):
    rows = []
    for name, (diagnostics, metrics) in analyses.items():
        rows.append(
            {
                "name": name.replace("__", "."),
                "diagnostics": diagnostics,
                "metrics": {k: {"value": v} for k, v in metrics.items()},
            }
        )
    return {"analyses": rows}


def _impact(quality):
    return _manifest(metria__verification_impact=({"quality": quality}, {}))


def test_trajectory_divergence_is_unresolved_with_competing_explanations():
    manifest = _manifest(
        kv_fidelity__trajectory_match=(
            {
                "divergence": {
                    "diverged_prompts": 3,
                    "compared_prompts": 10,
                    "earliest_first_divergence": 4,
                    "median_first_divergence": 9,
                    "by_category": [
                        {"category": "math", "diverged_prompts": 3, "n_prompts": 4},
                        {"category": "chat", "diverged_prompts": 0, "n_prompts": 6},
                    ],
                }
            },
            {},
        )
    )
    (finding,) = dg._trajectory(manifest)
    assert finding["status"] == "unresolved"
    assert "3 of 10" in finding["summary"] and "math 3/4" in finding["summary"]
    assert "chat" not in finding["summary"]
    assert any("A/A" in item for item in finding["competing_explanations"])
    assert dg._trajectory(_manifest()) == []
    quiet = _manifest(
        kv_fidelity__trajectory_match=({"divergence": {"diverged_prompts": 0}}, {})
    )
    assert dg._trajectory(quiet) == []


def _quality(reference, candidate, *, failed=(), paired=None):
    quality = {
        "status": "available",
        "reference_passed": reference,
        "candidate_passed": candidate,
        "check_count_per_role": 20,
        "failed_candidate_checks": [{"kind": kind} for kind in failed],
    }
    if paired is not None:
        quality["paired"] = paired
    return quality


def test_quality_findings_and_paired_interval_verdicts():
    findings = dg._quality(_impact(_quality(20, 15, failed=["json_field"] * 5)))
    assert findings[0]["status"] == "observed"
    assert "{'json_field': 5}" in findings[0]["summary"]
    small = dg._quality(_impact(_quality(20, 19)))
    assert small[0]["status"] == "unresolved"
    assert dg._quality(_impact(_quality(20, 20))) == []
    assert dg._quality(_impact({"status": "unavailable"})) == []
    for interval, word, status in (
        ([-0.3, -0.1], "regressed", "observed"),
        ([0.05, 0.2], "improved", "observed"),
        ([-0.1, 0.1], "inconclusive", "unresolved"),
    ):
        paired = {
            "status": "available",
            "pass_rate_delta": sum(interval) / 2,
            "clusters": 30,
            "interval": interval,
        }
        (finding,) = dg._quality(_impact(_quality(20, 20, paired=paired)))
        assert word in finding["summary"] and finding["status"] == status
    underpowered = {"status": "underpowered", "clusters": 3}
    assert dg._quality(_impact(_quality(20, 20, paired=underpowered))) == []


def test_drift_batching_and_streaming_findings():
    manifest = _manifest(
        metria__trajectory_kld=({}, {"trajectory_kld_mean": 0.02}),
        metria__batch_invariance=({}, {"reference_batch_invariance": 0.75}),
        metria__streaming_latency=({"candidate": {"errors": {"deadline": 2}}}, {}),
    )
    ids = {finding["id"]: finding for finding in dg._drift(manifest)}
    assert set(ids) == {
        "distribution_drift",
        "batching_nondeterminism",
        "streaming_errors",
    }
    assert ids["batching_nondeterminism"]["status"] == "observed"
    assert "deadline" in ids["streaming_errors"]["summary"]
    clean = _manifest(
        metria__trajectory_kld=({}, {"trajectory_kld_mean": 0.0}),
        metria__batch_invariance=({}, {"reference_batch_invariance": 1.0}),
        metria__streaming_latency=({"candidate": {"errors": {}}}, {}),
    )
    assert dg._drift(clean) == []


def test_environment_and_comparison_findings():
    records = {
        "reference": {
            "numerics_environment": {"NCCL_P2P_DISABLE": "1", "OMP_NUM_THREADS": "4"}
        },
        "candidate": {"numerics_environment": {"OMP_NUM_THREADS": "8"}},
    }
    (finding,) = dg._environment(records)
    assert "NCCL_P2P_DISABLE, OMP_NUM_THREADS" in finding["summary"]
    same = {
        "reference": {"numerics_environment": {"A": "1"}},
        "candidate": {"numerics_environment": {"A": "1"}},
    }
    assert dg._environment(same) == [] and dg._environment({}) == []
    manifest = {
        "comparison": {"issues": [{"dimension": "model"}, {"dimension": "model"}]},
        "records": {"candidate": {"evidence_gaps": ["gap a", "gap a"]}},
    }
    findings = {f["id"]: f for f in dg._comparison(manifest)}
    assert findings["not_comparable"]["summary"].endswith("model")
    assert findings["evidence_gaps"]["summary"] == "gap a"


def test_follow_ups_are_one_factor_plans_that_never_run():
    manifest = {
        "analyses": [
            {
                "name": "kv_fidelity.trajectory_match",
                "diagnostics": {"divergence": {"compared_prompts": 25}},
            }
        ],
        "change": {
            "reference": {"kv_cache_dtype": "auto", "tensor_parallel_size": 1},
            "candidate": {"kv_cache_dtype": "fp8", "tensor_parallel_size": 2},
        },
    }
    findings = [
        {"id": "trajectory_divergence", "status": "unresolved"},
        {"id": "numerics_environment", "status": "unresolved"},
        {"id": "batching_nondeterminism", "status": "observed"},
    ]
    plans = {plan["id"]: plan for plan in dg._follow_ups(manifest, findings)}
    assert set(plans) == {
        "a_a_baseline",
        "isolate_kv_cache_dtype",
        "isolate_tensor_parallel_size",
        "align_environment",
        "sequential_only",
    }
    assert plans["a_a_baseline"]["estimated_requests"] == 50
    assert plans["isolate_kv_cache_dtype"]["addresses"] == ["trajectory_divergence"]
    assert all("never runs" in plan["run_by"] for plan in plans.values())
    single = {**manifest, "change": {"reference": {"a": 1}, "candidate": {"a": 2}}}
    assert "isolate_a" not in {p["id"] for p in dg._follow_ups(single, findings)}
    assert dg._follow_ups({}, []) == []


def _cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = main([str(a) for a in argv], stdout=out, stderr=err)
    return code, out.getvalue() + err.getvalue()


def test_diagnose_real_bundles(tmp_path):
    passing = _bundle(tmp_path, synthetic=True)[0]
    report = dg.diagnose(passing)
    assert report["schema"] == dg.SCHEMA and report["fixture_only"] is True
    assert {f["id"] for f in report["findings"]} == {"trajectory_divergence"}
    assert report["follow_ups"][0]["id"] == "a_a_baseline"
    text = dg.render(report)
    assert "Synthetic demo evidence" in text and "Follow-up plans (not run)" in text
    assert "Synthetic fixture prompt" not in text  # never prompt text
    invalid = _bundle(tmp_path, "not-comparable")[0]
    ids = {f["id"] for f in dg.diagnose(invalid)["findings"]}
    assert "not_comparable" in ids or "evidence_gaps" in ids
    code, output = _cli("diagnose", passing, "--json")
    assert code == 0 and json.loads(output)["verdict"] == "PASS"
    code, output = _cli("diagnose", passing)
    assert code == 0 and output.startswith("# Diagnosis (PASS")
    (passing / "report.md").write_text("edited")
    code, output = _cli("diagnose", passing)
    assert code == 2 and "metria: error" in output


def test_render_without_findings():
    report = {
        "verdict": "VERIFIED",
        "scope": "x",
        "fixture_only": False,
        "findings": [],
        "follow_ups": [],
        "limitations": "limits",
    }
    assert "No differences were found" in dg.render(report)
