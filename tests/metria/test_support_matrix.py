"""The support matrix stays true to the code and retained evidence (#250)."""

from __future__ import annotations

import io
import json
from datetime import date
from pathlib import Path

from metria import support_matrix as sm
from metria import verification_schema
from metria.cli import main
from metria.verification_kv_precision import QUALIFIED_KV_VERSIONS
from metria.verification_parallelism import (
    PARALLELISM_SCOPE,
    QUALIFIED_PARALLEL_VERSIONS,
)
from metria.verification_upgrade import UPGRADE_VERSIONS
from metria.verification_vllm import QUALIFIED_VLLM_VERSIONS

ROOT = Path(__file__).resolve().parents[2]


def _by_key():
    return {entry.key: entry for entry in sm.entries()}


def test_every_verification_scope_is_listed_once():
    scopes = {
        value
        for name, value in vars(verification_schema).items()
        if name.endswith("_SCOPE") and isinstance(value, str)
    } | {PARALLELISM_SCOPE}
    keys = [entry.key for entry in sm.entries()]
    assert len(keys) == len(set(keys))
    profiles = {entry.key for entry in sm.entries() if entry.kind == "profile"}
    assert profiles == scopes


def test_versions_are_the_enforced_constants():
    entries = _by_key()
    assert set(entries[verification_schema.VLLM_VERIFICATION_SCOPE].versions) == set(
        QUALIFIED_VLLM_VERSIONS
    )
    assert set(entries[verification_schema.VLLM_KV_PRECISION_SCOPE].versions) == set(
        QUALIFIED_KV_VERSIONS
    )
    assert set(entries[PARALLELISM_SCOPE].versions) == set(QUALIFIED_PARALLEL_VERSIONS)
    assert entries[verification_schema.VLLM_UPGRADE_SCOPE].versions == tuple(
        UPGRADE_VERSIONS
    )
    build_script = (ROOT / "tools/qualification/build_llamacpp_cpu.sh").read_text()
    assert f"revision={sm._LLAMACPP_REVISION}" in build_script


def test_statuses_evidence_and_guides_are_consistent():
    for entry in sm.entries():
        assert entry.status in sm.STATUSES and entry.kind in {
            "profile",
            "feature",
            "formal",
            "engine",
        }
        if entry.kind == "formal":
            # Formal results are model-scoped: never presented as native qualification.
            assert entry.status == "staged" and entry.evidence, entry.key
        for path in entry.evidence:
            assert (ROOT / path).is_file(), path
        if entry.guide is not None:
            assert (ROOT / "docs/guides" / entry.guide).is_file(), entry.guide
        if entry.status == "qualified":
            # Qualified means retained native (or method) evidence with a date.
            assert entry.evidence and entry.qualified_on, entry.key
        if entry.status == "candidate":
            assert not entry.evidence and not entry.versions and entry.guide is None
        assert entry.requalify_when


def test_review_dates_and_due_flags():
    entry = _by_key()[verification_schema.VERIFICATION_SCOPE]
    assert entry.review_by == "2027-03-26"  # 180 days after 2026-09-27
    assert entry.as_mapping(date(2027, 3, 26))["review_due"] is False
    assert entry.as_mapping(date(2027, 3, 27))["review_due"] is True
    assert "review_due" not in entry.as_mapping()
    assert _by_key()["engine:sglang"].review_by is None


def test_reference_page_is_generated_from_the_matrix():
    page = (ROOT / "docs/reference/support-matrix.md").read_text(encoding="utf-8")
    assert page == sm.render_markdown(), (
        "run: metria support --markdown > docs/reference/support-matrix.md"
    )


def _cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = main(list(argv), stdout=out, stderr=err)
    return code, out.getvalue() + err.getvalue()


def test_cli_text_json_and_markdown(monkeypatch):
    code, output = _cli("support")
    assert code == 0 and "qualified vLLM FP8 KV cache" in output
    assert "candidate SGLang" in output
    code, output = _cli("support", "--json")
    data = json.loads(output)
    assert data["schema"] == sm.SCHEMA and len(data["entries"]) == len(sm.entries())
    assert all("review_due" in row for row in data["entries"] if row["review_by"])
    code, output = _cli("support", "--markdown")
    assert output == sm.render_markdown()
    out = io.StringIO()
    args = type("Args", (), {"markdown": False, "json_output": False})()
    sm.support_command(args, out, today=date(2030, 1, 1))
    assert "(review due)" in out.getvalue()
