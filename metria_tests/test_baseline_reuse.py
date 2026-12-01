"""``metria verify --baseline``: reuse an eligible stored reference run."""

from __future__ import annotations

import contextlib
import io
import json
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from metria_tests.test_baseline import _bundle

from metria import baseline, verification
from metria._demo_worker import _completion
from metria.cli import main
from metria.hardware import HardwareFingerprint
from metria.pilot import _read_evidence
from metria.policies import PolicyCriterion, VerificationPolicy
from metria.recipes import dump_study_recipe, load_study_recipe
from metria.records import load_run_record
from metria.runtimes import llamacpp

DAY = timedelta(days=1)


@contextlib.contextmanager
def _fixture_runtime(calls: list[int]):
    fake = _completion("pass")

    def counting(argv, **kwargs):
        calls.append(int(argv[argv.index("-t") + 1]))
        return fake(argv, **kwargs)

    with (
        patch.object(llamacpp.subprocess, "run", counting),
        patch.object(llamacpp, "time", SimpleNamespace(monotonic=lambda: 1.0)),
        patch.object(
            verification,
            "capture_hardware_fingerprint",
            lambda: HardwareFingerprint(platform={"system": "synthetic-fixture"}),
        ),
        patch.object(verification, "VERIFICATION_SCOPE", "synthetic_fixture.v1"),
    ):
        yield


def _store(tmp_path, performance=None):
    evidence, recipe_path, _ = _bundle(tmp_path)
    receipt = baseline.capture(
        evidence,
        recipe_path,
        tmp_path / "store",
        max_age=7 * DAY,
        performance_max_age=performance,
    )
    return tmp_path / "store" / receipt["baseline_id"], recipe_path


def _verify(recipe, output, **options):
    calls: list[int] = []
    with _fixture_runtime(calls):
        result = verification.verify_recipe(recipe, output, **options)
    return result, calls


def test_eligible_baseline_replaces_only_the_reference_run(tmp_path):
    path, recipe_path = _store(tmp_path, performance=DAY)
    recipe = load_study_recipe(recipe_path)
    result, calls = _verify(recipe, tmp_path / "out", baseline=path)
    assert calls and set(calls) == {2}, "the reference (1 thread) must not run"
    manifest = result.manifest
    assert manifest["verdict"] == "PASS"
    info = manifest["baseline"]
    assert info["used"] and info["baseline_id"] == path.name
    assert list(info["reused_for"]) == list(baseline.FAMILIES)
    assert manifest["performance"]["available"] is True
    reference = load_run_record(tmp_path / "out" / "reference.run.json")
    original = load_run_record(path / "reference.run.json")
    assert reference.evidence == original.evidence
    assert reference.provenance["baseline"]["baseline_id"] == path.name
    assert (
        reference.provenance["baseline"]["verification"]
        == (original.provenance["verification"])
    )
    assert (
        "Reference reused from baseline" in (tmp_path / "out" / "report.md").read_text()
    )
    # The output remains a self-consistent bundle that tools can re-validate.
    _read_evidence((tmp_path / "out").resolve())


def test_timing_is_withheld_without_a_performance_window(tmp_path):
    path, recipe_path = _store(tmp_path)
    result, calls = _verify(
        load_study_recipe(recipe_path), tmp_path / "out", baseline=path
    )
    info = result.manifest["baseline"]
    assert list(info["reused_for"]) == ["behavior", "quality"]
    assert list(info["reasons"]["timing"]) == [
        "no performance reuse window was set at capture"
    ]
    assert result.manifest["performance"]["available"] is False
    report = (tmp_path / "out" / "report.md").read_text()
    assert "timing not reused" in report and "Performance impact unavailable" in report


def test_timing_policy_refuses_reuse_without_timing_eligibility(tmp_path):
    path, recipe_path = _store(tmp_path)
    recipe = load_study_recipe(recipe_path)
    gated = replace(recipe)
    # A real timing policy also declares the impact analysis, which would make
    # behavior ineligible first; attach it directly to reach the timing guard.
    object.__setattr__(
        gated,
        "policy",
        VerificationPolicy(
            (PolicyCriterion("performance.latency_ratio", "1", maximum=1.5),)
        ),
    )
    with pytest.raises(baseline.BaselineIneligible, match="performance.latency_ratio"):
        _verify(gated, tmp_path / "out", baseline=path)
    assert not (tmp_path / "out").exists()


def _changed_workload(recipe):
    configs = {
        name: {**config, "prompts": [{"id": "x", "prompt": "other", "category": "c"}]}
        for name, config in recipe.measurement_configs.items()
    }
    return replace(recipe, measurement_configs=configs)


def test_ineligible_baseline_fails_or_falls_back_explicitly(tmp_path):
    path, recipe_path = _store(tmp_path, performance=DAY)
    changed = _changed_workload(load_study_recipe(recipe_path))
    with pytest.raises(baseline.BaselineIneligible, match="workload or task checks"):
        _verify(changed, tmp_path / "strict", baseline=path)
    result, calls = _verify(
        changed, tmp_path / "fresh", baseline=path, fresh_if_ineligible=True
    )
    assert sorted(set(calls)) == [1, 2], "both sides run fresh"
    info = result.manifest["baseline"]
    assert info["used"] is False and "workload or task checks" in info["reason"]
    assert (
        "not used; ran a fresh paired" in (tmp_path / "fresh" / "report.md").read_text()
    )


def test_tampered_baseline_never_falls_back_silently(tmp_path):
    path, recipe_path = _store(tmp_path)
    (path / "report.md").write_text("edited")
    with pytest.raises(baseline.BaselineError):
        _verify(
            load_study_recipe(recipe_path),
            tmp_path / "out",
            baseline=path,
            fresh_if_ineligible=True,
        )


def test_isolated_profiles_refuse_reuse(tmp_path, monkeypatch):
    route = SimpleNamespace(isolated=True, run_executor=None)
    monkeypatch.setattr(verification, "_verification_route", lambda recipe: route)
    with pytest.raises(ValueError, match="isolated native vLLM"):
        verification.verify_recipe(object(), tmp_path / "out", baseline=tmp_path)


def test_reference_digest_mismatch_is_rejected(tmp_path, monkeypatch):
    path, recipe_path = _store(tmp_path)
    monkeypatch.setattr("metria.baseline_reuse.run_record_digest", lambda record: "0")
    with pytest.raises(baseline.BaselineError, match="digest"):
        _verify(load_study_recipe(recipe_path), tmp_path / "out", baseline=path)


def test_cli_verify_with_baseline(tmp_path):
    path, recipe_path = _store(tmp_path, performance=DAY)
    out, err = io.StringIO(), io.StringIO()
    with _fixture_runtime([]):
        code = main(
            [
                "verify",
                str(recipe_path),
                "--output",
                str(tmp_path / "o"),
                "--json",
                "--baseline",
                str(path),
            ],
            stdout=out,
            stderr=err,
        )
    assert code == 0, err.getvalue()
    assert json.loads(out.getvalue())["baseline"]["used"] is True
    changed = tmp_path / "changed.json"
    dump_study_recipe(changed, _changed_workload(load_study_recipe(recipe_path)))
    out, err = io.StringIO(), io.StringIO()
    with _fixture_runtime([]):
        code = main(
            [
                "verify",
                str(changed),
                "--output",
                str(tmp_path / "x"),
                "--baseline",
                str(path),
            ],
            stdout=out,
            stderr=err,
        )
    assert code == 2 and "not eligible" in out.getvalue() + err.getvalue()
