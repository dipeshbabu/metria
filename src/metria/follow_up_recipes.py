"""Reviewable one-factor follow-up recipes from a diagnosis (#249 step 2).

``metria diagnose BUNDLE --recipe RECIPE --emit-follow-ups DIR`` turns the
diagnosis's follow-up *plans* into recipe files the user can review and run
themselves. Nothing is run, deployed or changed.

* The bundle is re-validated first. An invalid or tampered bundle produces no
  recipes, only the reason (from ``diagnose``).
* The recipe must be the one that produced the bundle: its digest must equal
  the bundle's ``recipe_digest``. Otherwise stale or unknown evidence would
  be silently filled in.
* Each generated recipe changes **one** factor. Its lineage records exactly
  which recipe paths differ from the source, and the recipe is re-validated
  with the endpoint contract (derived ``comparison.vary``, analyses, trial
  policy).
* Plans that a recipe cannot express (for example aligning the server's
  numerics environment) are listed as ``manual`` with the reason.

Supported plans, for endpoint recipes:

* ``a_a_baseline``: the candidate declares the reference's configuration.
  Point the candidate URL at a second reference replica, or at the same
  server.
* ``isolate_<key>``: the candidate differs from the reference only in
  ``<key>``. Deploy that candidate before running.
* ``sequential_only``: the same comparison without the concurrency pass.

The diagnosis verdict and the original bundle are never modified.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

SCHEMA = "metria.follow_up_recipes.v1"
VERSION = "1"


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, Mapping):
        items: list[tuple[str, Any]] = [(str(k), v) for k, v in value.items()]
    elif isinstance(value, list):
        items = [(str(i), v) for i, v in enumerate(value)]
    else:
        return {prefix: json.dumps(value, sort_keys=True)}
    out: dict[str, Any] = {}
    for key, item in items:
        out.update(_flatten(item, f"{prefix}.{key}" if prefix else key))
    return out or {prefix: json.dumps(value)}


def changed_paths(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[str]:
    left, right = _flatten(before), _flatten(after)
    return sorted(
        path for path in set(left) | set(right) if left.get(path) != right.get(path)
    )


def _rederive(data: dict[str, Any]) -> Any:
    """Rebuild comparison.vary, analyses and trial policies, then validate."""

    from .recipes import study_recipe_from_data
    from .verification_endpoint import (
        analyses,
        derived_vary,
        trial_identity,
        validate_endpoint_recipe,
    )

    config = data["measurement_configs"]["kv_fidelity.decode_time_trajectory"]
    for run in data["study"]["runs"]:
        run["trial_policy"] = json.loads(json.dumps(trial_identity(config)))
    data["study"]["comparison"]["analyses"] = list(analyses(config))
    draft = study_recipe_from_data(data)
    left, right = draft.study.runs
    data["study"]["comparison"]["vary"] = sorted(derived_vary(left, right))
    recipe = study_recipe_from_data(data)
    validate_endpoint_recipe(recipe)
    return recipe


def _transform(plan_id: str, data: dict[str, Any]) -> dict[str, Any] | str:
    """The one-factor recipe data for a plan, or why no recipe can express it."""

    runs = data["study"]["runs"]
    reference, candidate = runs[0]["runtime"], runs[1]["runtime"]
    if plan_id == "a_a_baseline":
        candidate["declared"] = copy.deepcopy(reference.get("declared", {}))
        return data
    if plan_id.startswith("isolate_"):
        key = plan_id.removeprefix("isolate_")
        target = (candidate.get("declared") or {}).get(key)
        candidate["declared"] = copy.deepcopy(reference.get("declared", {}))
        candidate["declared"][key] = target
        return data
    if plan_id == "sequential_only":
        config = data["measurement_configs"]["kv_fidelity.decode_time_trajectory"]
        if "concurrency" not in config:
            return "the recipe has no concurrency pass to remove"
        del config["concurrency"]
        return data
    return "this change is outside the recipe (server environment); make it by hand"


def generate(
    bundle: str | Path, recipe_path: str | Path
) -> tuple[dict[str, Any], dict[str, str]]:
    """Lineage and generated recipe JSON texts (file name -> text)."""

    from .diagnosis import diagnose
    from .recipes import (
        load_study_recipe,
        study_recipe_digest,
        study_recipe_to_data,
        study_recipe_to_json,
    )
    from .verification_endpoint import is_endpoint_recipe

    report = diagnose(bundle)  # raises on invalid or tampered evidence
    manifest = json.loads(
        (Path(bundle) / "verification.json").read_text(encoding="utf-8")
    )
    recipe = load_study_recipe(recipe_path)
    source_digest = study_recipe_digest(recipe)
    if manifest.get("recipe_digest") != source_digest:
        raise ValueError(
            "the recipe is not the one that produced this bundle (recipe digest differs)"
        )
    if not is_endpoint_recipe(recipe):
        raise ValueError("follow-up recipes are generated for endpoint recipes only")
    source = study_recipe_to_data(recipe)
    files: dict[str, str] = {}
    rows = []
    for plan in report["follow_ups"]:
        row = {
            "id": plan["id"],
            "purpose": plan["purpose"],
            "one_factor_change": plan["one_factor_change"],
            "addresses": plan["addresses"],
            "estimated_requests": plan["estimated_requests"],
        }
        data = _transform(plan["id"], copy.deepcopy(source))
        if isinstance(data, str):
            rows.append({**row, "status": "manual", "reason": data})
            continue
        generated = _rederive(data)
        text = study_recipe_to_json(generated) + "\n"
        name = f"{plan['id']}.json"
        files[name] = text
        rows.append(
            {
                **row,
                "status": "generated",
                "recipe_file": name,
                "recipe_digest": study_recipe_digest(generated),
                "changed_paths": changed_paths(source, study_recipe_to_data(generated)),
            }
        )
    lineage = {
        "schema": SCHEMA,
        "version": VERSION,
        "source_bundle_files_sha256": report["bundle_files_sha256"],
        "source_recipe_digest": source_digest,
        "source_verdict": report["verdict"],
        "follow_ups": rows,
        "total_estimated_requests": sum(
            r["estimated_requests"] or 0 for r in rows if r["status"] == "generated"
        ),
        "run_by": "you, after review; Metria never runs, deploys or schedules follow-ups",
    }
    return lineage, files


def emit(
    bundle: str | Path, recipe_path: str | Path, output: str | Path
) -> dict[str, Any]:
    """Write the recipes and lineage to a new directory, atomically."""

    target = Path(output)
    if target.exists():
        raise FileExistsError("output already exists; choose a new directory")
    lineage, files = generate(bundle, recipe_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".follow-ups-", dir=target.parent))
    try:
        for name, text in files.items():
            (staging / name).write_bytes(text.encode("utf-8"))
        body = json.dumps(lineage, indent=2, sort_keys=True) + "\n"
        (staging / "follow-ups.json").write_bytes(body.encode("utf-8"))
        os.replace(staging, target)
    except BaseException:
        for child in staging.iterdir():
            child.unlink()
        staging.rmdir()
        raise
    return lineage
