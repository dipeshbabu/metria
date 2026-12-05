"""Support-matrix checks in metria doctor before launch (#250 step 2)."""

from __future__ import annotations

import io
import json
from datetime import date

from metria import doctor, support_matrix
from metria.cli import main
from metria.recipes import (
    dump_study_recipe,
    load_study_recipe,
    study_recipe_from_data,
    study_recipe_to_data,
)

from .test_baseline import _bundle
from .test_endpoint_verify import _recipe, servers  # noqa: F401


def _status(checks):
    return [(c.name, c.status) for c in checks]


def test_staged_endpoint_profile_warns(servers, tmp_path):  # noqa: F811
    path = tmp_path / "endpoint.json"
    dump_study_recipe(path, _recipe(tmp_path))
    checks = doctor.check_recipe(path)
    assert _status(checks) == [("support", "warn")]
    assert "staged" in checks[0].detail


def test_qualified_profile_is_ok_until_its_review_is_due(tmp_path):
    _, recipe_path, _ = _bundle(tmp_path)
    ok = doctor.check_recipe(recipe_path, today=date(2026, 1, 1))
    assert _status(ok) == [("support", "ok")] and "qualified" in ok[0].detail
    late = doctor.check_recipe(recipe_path, today=date(2099, 1, 1))
    assert _status(late) == [("support", "warn")] and "review was due" in late[0].detail


def test_candidate_engines_and_unknown_recipes_fail(servers, tmp_path):  # noqa: F811
    data = study_recipe_to_data(_recipe(tmp_path))
    for run in data["study"]["runs"]:
        run["runtime"]["name"] = "sglang"
    path = tmp_path / "sglang.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    checks = doctor.check_recipe(path)
    assert (
        _status(checks) == [("support", "fail")]
        and "SGLang is not supported" in checks[0].detail
    )
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    assert _status(doctor.check_recipe(bad)) == [("recipe", "fail")]


def test_recipe_no_profile_accepts_fails(servers, tmp_path):  # noqa: F811
    recipe = _recipe(tmp_path)
    data = study_recipe_to_data(recipe)
    data["study"]["comparison"]["vary"] = []
    path = tmp_path / "broken.json"
    dump_study_recipe(path, study_recipe_from_data(data))
    checks = doctor.check_recipe(path)
    assert (
        _status(checks) == [("support", "fail")]
        and "no qualified verification profile" in checks[0].detail
    )


def test_unlisted_profile_warns(servers, tmp_path, monkeypatch):  # noqa: F811
    path = tmp_path / "endpoint.json"
    dump_study_recipe(path, _recipe(tmp_path))
    real = support_matrix.entries
    monkeypatch.setattr(
        support_matrix,
        "entries",
        lambda: tuple(
            e for e in real() if e.kind != "profile" or "endpoint" not in e.key
        ),
    )
    checks = doctor.check_recipe(path)
    assert (
        checks[0].status == "warn" and "not in the support matrix" in checks[0].detail
    )
    assert load_study_recipe(path) is not None


def test_cli_reports_support_in_json(servers, tmp_path):  # noqa: F811
    path = tmp_path / "endpoint.json"
    dump_study_recipe(path, _recipe(tmp_path))
    out = io.StringIO()
    code = main(
        ["doctor", "--no-gpus", "--recipe", str(path), "--json"],
        stdout=out,
        stderr=io.StringIO(),
    )
    report = json.loads(out.getvalue())
    support = [c for c in report["checks"] if c["name"] == "support"]
    assert support and support[0]["status"] == "warn"
    assert code in (0, 1)
