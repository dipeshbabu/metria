"""Reviewable one-factor follow-up recipes from a diagnosis (#249 step 2)."""

from __future__ import annotations

import io
import json

import pytest

from metria import follow_up_recipes as fr
from metria.cli import main
from metria.recipes import dump_study_recipe, load_study_recipe, study_recipe_to_data

from .test_endpoint_verify import _recipe, _verify, servers  # noqa: F401

TWO_FACTORS = {
    "reference": {"max_model_len": 4096},
    "candidate": {"max_model_len": 2048},
}


def _bundle(servers, tmp_path, **declared):  # noqa: F811
    servers[1].token_offset = 5  # the candidate's trajectories change
    recipe = _recipe(tmp_path, **declared)
    path = tmp_path / "recipe.json"
    dump_study_recipe(path, recipe)
    result = _verify(recipe, tmp_path / "bundle")
    return result.output_dir, path


def test_two_factor_change_yields_a_a_and_isolation_recipes(servers, tmp_path):  # noqa: F811
    bundle, recipe = _bundle(servers, tmp_path, **TWO_FACTORS)
    lineage = fr.emit(bundle, recipe, tmp_path / "follow-ups")
    rows = {row["id"]: row for row in lineage["follow_ups"]}
    assert set(rows) == {"isolate_kv_cache_dtype", "isolate_max_model_len"}
    assert all(row["status"] == "generated" for row in rows.values())
    verdict = json.loads((bundle / "verification.json").read_text(encoding="utf-8"))[
        "verdict"
    ]
    assert lineage["source_verdict"] == verdict and "never runs" in lineage["run_by"]
    out = tmp_path / "follow-ups"
    isolate = load_study_recipe(out / "isolate_kv_cache_dtype.json")
    declared = [run.runtime["declared"] for run in isolate.study.runs]
    assert declared[0]["max_model_len"] == declared[1]["max_model_len"] == 4096
    assert (declared[0]["kv_cache_dtype"], declared[1]["kv_cache_dtype"]) == (
        "auto",
        "fp8",
    )
    # Only the intended factor (and the vary paths derived from it) changed.
    changed = rows["isolate_kv_cache_dtype"]["changed_paths"]
    assert "study.runs.1.runtime.declared.max_model_len" in changed
    assert not any("kv_cache_dtype" in path and "runs" in path for path in changed)
    lineage_file = json.loads((out / "follow-ups.json").read_text(encoding="utf-8"))
    assert lineage_file == lineage


def test_stale_recipe_or_existing_output_is_refused(servers, tmp_path):  # noqa: F811
    bundle, recipe = _bundle(servers, tmp_path, **TWO_FACTORS)
    other = _recipe(tmp_path, candidate={"kv_cache_dtype": "fp8_e5m2"})
    stale = tmp_path / "other.json"
    dump_study_recipe(stale, other)
    with pytest.raises(ValueError, match="recipe digest differs"):
        fr.emit(bundle, stale, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    (tmp_path / "taken").mkdir()
    with pytest.raises(FileExistsError):
        fr.emit(bundle, recipe, tmp_path / "taken")


def test_tampered_bundle_produces_no_recipes(servers, tmp_path):  # noqa: F811
    bundle, recipe = _bundle(servers, tmp_path, **TWO_FACTORS)
    report = bundle / "report.md"
    report.write_text(report.read_text(encoding="utf-8") + "edited\n", encoding="utf-8")
    with pytest.raises(Exception):  # noqa: B017 - any validation error
        fr.emit(bundle, recipe, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_transforms_and_manual_plans(servers, tmp_path):  # noqa: F811
    recipe = _recipe(tmp_path, **TWO_FACTORS)
    data = study_recipe_to_data(recipe)
    assert fr._transform("sequential_only", json.loads(json.dumps(data))) == (
        "the recipe has no concurrency pass to remove"
    )
    assert "by hand" in fr._transform("align_environment", data)
    config = data["measurement_configs"]["kv_fidelity.decode_time_trajectory"]
    config["concurrency"] = {"max_in_flight": 2, "rounds": 2}
    sequential = fr._transform("sequential_only", json.loads(json.dumps(data)))
    assert (
        "concurrency"
        not in sequential["measurement_configs"]["kv_fidelity.decode_time_trajectory"]
    )
    assert fr.changed_paths({"a": {"b": 1}}, {"a": {"b": 2, "c": 3}}) == ["a.b", "a.c"]
    baseline = fr._rederive(
        fr._transform(
            "a_a_baseline", json.loads(json.dumps(study_recipe_to_data(recipe)))
        )
    )
    a, b = (run.runtime["declared"] for run in baseline.study.runs)
    assert dict(a) == dict(b)
    assert "runtime.declared.kv_cache_dtype" not in baseline.study.comparison.vary


def test_cli(servers, tmp_path):  # noqa: F811
    bundle, recipe = _bundle(servers, tmp_path, **TWO_FACTORS)
    out = io.StringIO()
    code = main(
        [
            "diagnose",
            str(bundle),
            "--recipe",
            str(recipe),
            "--emit-follow-ups",
            str(tmp_path / "f"),
        ],
        stdout=out,
        stderr=io.StringIO(),
    )
    assert (
        code == 0
        and "generated isolate_kv_cache_dtype: isolate_kv_cache_dtype.json"
        in out.getvalue()
    )
    assert (
        main(
            ["diagnose", str(bundle), "--emit-follow-ups", str(tmp_path / "g")],
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        == 2
    )
