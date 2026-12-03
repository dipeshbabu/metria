"""Release gate decisions, summaries and the reusable GitHub Action."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import pytest
from metria_tests.test_baseline import _bundle

from metria import gate
from metria.cli import main
from metria.verification import render_verification

ROOT = Path(__file__).resolve().parents[1]


def _rewrite(bundle: Path, **changes) -> Path:
    data = json.loads((bundle / "verification.json").read_text(encoding="utf-8"))
    for key, value in changes.items():
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
    text = json.dumps(data, indent=2, sort_keys=True) + "\n"
    (bundle / "verification.json").write_text(text, encoding="utf-8")
    (bundle / "manifest.json").write_text(text, encoding="utf-8")
    (bundle / "report.md").write_text(render_verification(data), encoding="utf-8")
    return bundle


@pytest.fixture
def passing(tmp_path):
    return _bundle(tmp_path)[0]


def test_policy_pass_is_eligible_for_promotion(passing):
    decision, manifest = gate.evaluate_gate(passing, expected_exit=0)
    assert decision["decision"] == "ELIGIBLE" and decision["reasons"] == []
    assert set(decision["files_sha256"]) == {
        "verification.json",
        "reference.run.json",
        "candidate.run.json",
        "report.md",
    }
    summary = gate.render_summary(decision, manifest)
    assert "Metria gate: ELIGIBLE" in summary
    assert "`behavior.trajectory_agreement` | >= 0.6" in summary
    assert "Synthetic fixture prompt" not in summary  # never prompts or text


def test_verified_without_policy_is_not_approval(passing):
    _rewrite(
        passing,
        verdict="VERIFIED",
        policy=None,
        policy_status="NOT_CONFIGURED",
        acceptance_policy_evaluated=False,
    )
    decision, manifest = gate.evaluate_gate(passing)
    assert decision["decision"] == "BLOCKED"
    assert "not approval" in decision["reasons"][0]
    assert "No policy was evaluated." in gate.render_summary(decision, manifest)
    assert gate.evaluate_gate(passing, "verification")[0]["eligible"]


def test_policy_failure_lists_failing_targets(tmp_path):
    bundle = _bundle(tmp_path, "fail")[0]
    decision, manifest = gate.evaluate_gate(bundle)
    assert decision["verdict"] == "FAIL"
    assert decision["reasons"] == [
        "verdict is FAIL",
        "policy target behavior.trajectory_agreement: FAIL",
    ]
    assert "| FAIL |" in gate.render_summary(decision, manifest)


def test_not_comparable_is_blocked_in_every_mode(tmp_path):
    bundle = _bundle(tmp_path, "not-comparable")[0]
    for mode in gate.MODES:
        decision, _ = gate.evaluate_gate(bundle, mode)
        assert decision["reasons"][0] == "verdict is NOT_COMPARABLE"


@pytest.mark.parametrize(
    ("verdict", "exit_code"),
    [("INSUFFICIENT_EVIDENCE", 4), ("EXECUTION_FAILED", 5), ("EXECUTION_FAILED", 130)],
)
def test_failed_insufficient_and_interrupted_runs_are_blocked(
    passing, verdict, exit_code
):
    _rewrite(passing, verdict=verdict, exit_code=exit_code, policy=None)
    decision, _ = gate.evaluate_gate(passing, "verification", expected_exit=exit_code)
    assert decision["decision"] == "BLOCKED"
    assert decision["reasons"] == [f"verdict is {verdict}"]


def test_missing_partial_and_forged_bundles_are_blocked(passing, tmp_path):
    decision, manifest = gate.evaluate_gate(tmp_path / "nowhere")
    assert (
        manifest is None and "no complete verification bundle" in decision["reasons"][0]
    )
    assert "No validated evidence" in gate.render_summary(decision, manifest)
    data = json.loads((passing / "verification.json").read_text(encoding="utf-8"))
    data["verdict"] = "PASS"
    data["policy_status"] = "PASS"
    data["records"]["candidate"]["record_digest"] = "0" * 64
    (passing / "verification.json").write_text(json.dumps(data), encoding="utf-8")
    decision, _ = gate.evaluate_gate(passing)
    assert decision["decision"] == "BLOCKED"
    assert "failed validation" in decision["reasons"][0]
    (passing / "candidate.run.json").unlink()
    assert gate.evaluate_gate(passing)[0]["decision"] == "BLOCKED"


def test_exit_status_mismatch_and_synthetic_evidence_block(tmp_path):
    bundle = _bundle(tmp_path)[0]
    decision, _ = gate.evaluate_gate(bundle, expected_exit=1)
    assert decision["reasons"] == ["verifier exited 1 but the bundle records 0"]
    (tmp_path / "s").mkdir()
    synthetic = _bundle(tmp_path / "s", synthetic=True)[0]
    decision, manifest = gate.evaluate_gate(synthetic)
    assert decision["reasons"] == ["the bundle is synthetic demo evidence"]
    assert "Synthetic demo evidence" in gate.render_summary(decision, manifest)


def test_unevaluated_policy_and_baseline_are_reported(passing):
    _rewrite(
        passing,
        acceptance_policy_evaluated=False,
        baseline={
            "baseline_id": "a" * 64,
            "used": True,
            "expires_at": "2099-01-01T00:00:00+00:00",
            "reused_for": ["behavior", "quality"],
            "reasons": {},
        },
    )
    decision, manifest = gate.evaluate_gate(passing)
    assert decision["reasons"] == ["the policy was not evaluated"]
    assert "reference baseline `aaaaaaaaaaaa`: reused" in gate.render_summary(
        decision, manifest
    )
    with pytest.raises(ValueError, match="gate mode"):
        gate.evaluate_gate(passing, "deploy")


def _cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = main([str(a) for a in argv], stdout=out, stderr=err)
    return code, out.getvalue() + err.getvalue()


def test_cli_gate_and_report(passing, tmp_path):
    summary = tmp_path / "summary.md"
    decision_file = tmp_path / "decision.json"
    code, output = _cli(
        "gate",
        passing,
        "--expect-exit",
        0,
        "--summary",
        summary,
        "--decision-output",
        decision_file,
        "--json",
    )
    assert code == 0 and json.loads(output)["decision"] == "ELIGIBLE"
    assert json.loads(decision_file.read_text())["eligible"] is True
    assert "Metria gate: ELIGIBLE" in summary.read_text()
    code, output = _cli("gate", tmp_path / "missing")
    assert code == 1 and "BLOCKED" in output
    code, output = _cli("report", passing)
    assert code == 0 and output.startswith("## Metria gate: ELIGIBLE")
    code, output = _cli("report", tmp_path / "missing", "--format", "json")
    assert code == 0 and json.loads(output)["decision"] == "BLOCKED"


def _steps(text: str) -> list[str]:
    body = text.split("\n  steps:\n", 1)[1]
    return ["    - " + chunk for chunk in body.split("\n    - ")[1:]]


def _run_block(step: str) -> str:
    return step.split("run: |", 1)[1] if "run: |" in step else ""


def test_action_is_pinned_and_injection_safe():
    # Parsed as text: PyYAML is not a declared test dependency.
    text = (ROOT / "action.yml").read_text(encoding="utf-8")
    assert "  using: composite" in text
    assert re.search(r"upload-evidence:\n(?:    .*\n)*?    default: \"false\"", text)
    assert re.search(r"  mode:\n(?:    .*\n)*?    default: promotion", text)
    uses = re.findall(r"uses: (\S+)", text)
    assert uses and all(
        re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", ref) for ref in uses
    ), uses
    steps = _steps(text)
    runs = [_run_block(step) for step in steps if _run_block(step)]
    assert len(runs) == 4
    for block in runs:
        # Inputs reach scripts only through env, never by interpolation.
        assert "${{" not in block
    gate_step = next(step for step in steps if "id: gate" in step)
    assert "if: always()" in gate_step
    raw = next(step for step in steps if "raw evidence" in step)
    assert "if: always() && inputs.upload-evidence == 'true'" in raw
    assert "continue-on-error" not in text
    assert "--signal=INT" in text
