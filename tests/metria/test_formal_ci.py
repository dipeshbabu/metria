"""Formal verification in CI: workflow, policy trust and demo cases (#291)."""

from __future__ import annotations

import io
import json
import re
import shutil
from pathlib import Path

import pytest

from metria.cli import main
from metria.formal import contracts as fc
from metria.formal import kernels as kn

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "examples/formal/ci"
WORKFLOW = ROOT / "examples/formal/github-actions-formal.yml"


def _cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = main([str(a) for a in argv], stdout=out, stderr=err)
    return code, out.getvalue() + err.getvalue()


def _evidence(tmp_path, name, *check):
    target = tmp_path / name
    if check:
        code, _ = _cli(
            "formal",
            "check-kernel",
            "--contract",
            DEMO / "contract.json",
            *check,
            "--output",
            target,
        )
        assert code in (0, 1, 3)
    else:
        target.mkdir()
    return target


def test_demo_assets_are_reproducible():
    contract = kn._contract("dot-int8xint4", ["int8", "int4"], [1, 4096])
    assert json.loads((DEMO / "contract.json").read_text(encoding="utf-8")) == contract
    policy = json.loads(
        (DEMO / "trusted-formal-policy.json").read_text(encoding="utf-8")
    )
    record = kn.check_reduction(
        contract,
        json.loads((DEMO / "candidate-tile16.json").read_text(encoding="utf-8")),
    )
    assert policy["mandatory"][0]["obligation"] == kn.documents(contract, record)[0]


@pytest.mark.parametrize(
    ("case", "check", "status", "outcome"),
    [
        (
            "eligible",
            ("--backend", "metria-reduction", "--spec", DEMO / "candidate-tile16.json"),
            0,
            "satisfied",
        ),
        (
            "counterexample",
            ("--backend", "metria-reduction", "--spec", DEMO / "candidate-tile32.json"),
            1,
            "not_satisfied",
        ),
        ("missing", (), 1, "missing"),
    ],
)
def test_demo_cases(tmp_path, case, check, status, outcome):
    evidence = _evidence(tmp_path, case, *check)
    summary = tmp_path / "summary.md"
    code, output = _cli(
        "formal",
        "requirements",
        "--policy",
        DEMO / "trusted-formal-policy.json",
        "--evidence",
        evidence,
        "--summary-file",
        summary,
    )
    assert code == status
    assert f"| {outcome} |" in summary.read_text(encoding="utf-8")
    assert "promotion still requires metria gate" in output


def test_unsupported_backend_blocks(tmp_path, monkeypatch):
    monkeypatch.setattr(kn.shutil, "which", lambda name: None)
    alive = ROOT / "artifacts/formal/kernels/alive2"
    evidence = _evidence(
        tmp_path,
        "unsupported",
        "--backend",
        "alive2",
        "--source",
        alive / "positive-src.ll",
        "--target",
        alive / "positive-tgt.ll",
    )
    code, output = _cli(
        "formal",
        "requirements",
        "--policy",
        DEMO / "trusted-formal-policy.json",
        "--evidence",
        evidence,
        "--json",
    )
    report = json.loads(output)
    assert code == 1 and report["formal_requirements"] == "blocked"
    assert report["obligations"][0]["reasons"] == ["the result is UNSUPPORTED"]


def test_legacy_and_tampered_evidence_cannot_satisfy(tmp_path):
    evidence = _evidence(
        tmp_path,
        "tampered",
        "--backend",
        "metria-reduction",
        "--spec",
        DEMO / "candidate-tile16.json",
    )
    result = json.loads((evidence / "result.json").read_text(encoding="utf-8"))
    result["obligation_sha256"] = (
        "0" * 64
    )  # evidence bound to a different (e.g. legacy) obligation
    (evidence / "result.json").write_text(json.dumps(result), encoding="utf-8")
    code, output = _cli(
        "formal",
        "requirements",
        "--policy",
        DEMO / "trusted-formal-policy.json",
        "--evidence",
        evidence,
    )
    assert code == 1 and "bound to a different obligation" in output
    duplicate = _evidence(
        tmp_path,
        "dup",
        "--backend",
        "metria-reduction",
        "--spec",
        DEMO / "candidate-tile16.json",
    )
    shutil.copy(duplicate / "result.json", duplicate / "result-copy.json")
    code, output = _cli(
        "formal",
        "requirements",
        "--policy",
        DEMO / "trusted-formal-policy.json",
        "--evidence",
        duplicate,
    )
    assert code == 1 and "duplicate" in output
    bad_policy = tmp_path / "policy.json"
    bad_policy.write_text(
        json.dumps({"schema": "metria.formal_policy.v1", "mandatory": []}),
        encoding="utf-8",
    )
    assert (
        _cli("formal", "requirements", "--policy", bad_policy, "--evidence", duplicate)[
            0
        ]
        == 2
    )


def test_workflow_is_pinned_trusted_and_fail_closed():
    text = WORKFLOW.read_text(encoding="utf-8")
    uses = re.findall(r"uses: (\S+)", text)
    assert uses and all(
        re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", ref) for ref in uses
    ), uses
    assert "continue-on-error" not in text and "pull_request_target" not in text
    assert "persist-credentials: false" in text
    # Inputs reach scripts only through env, never by interpolation inside run blocks.
    for block in re.findall(r"run: \|\n((?:          .*\n|\n)+)", text):
        assert "${{" not in block
    assert (
        'git show "origin/${TRUSTED_REF}:' in text
        and '"$RUNNER_TEMP/trusted-formal-policy.json"' in text
    )
    assert text.count("if: always()") == 2
    cases = re.findall(r"- case: (\w+)\n.*\n.*\n\s+expect: \"(\d)\"", text)
    assert dict(cases) == {
        "eligible": "0",
        "counterexample": "1",
        "unsupported": "1",
        "missing": "1",
    }


def test_action_accepts_trusted_formal_policy_only():
    text = (ROOT / "action.yml").read_text(encoding="utf-8")
    for name in ("formal-policy", "formal-evidence", "require-formal-policy"):
        assert re.search(rf"  {name}:\n(?:    .*\n)*?    default: ", text), name
    assert (
        'default: "false"'
        in text.split("require-formal-policy:")[1].split("output:")[0]
    )
    gate = text.split("id: gate")[1]
    assert "FORMAL_POLICY: ${{ inputs.formal-policy }}" in gate
    assert '"$workspace"/*) blocked' in gate
    assert "--require-formal-policy" in gate and "--formal-evidence" in gate


def test_requirements_report_is_valid_canonical_json(tmp_path):
    evidence = _evidence(
        tmp_path,
        "ok",
        "--backend",
        "metria-reduction",
        "--spec",
        DEMO / "candidate-tile16.json",
    )
    code, output = _cli(
        "formal",
        "requirements",
        "--policy",
        DEMO / "trusted-formal-policy.json",
        "--evidence",
        evidence,
        "--json",
    )
    assert code == 0
    report = json.loads(output)
    assert output.strip() == fc.canonical_json(report)
    assert (
        report["formal_requirements"] == "satisfied"
        and report["obligations"][0]["outcome"] == "satisfied"
    )
