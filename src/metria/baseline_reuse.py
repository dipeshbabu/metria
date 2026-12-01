"""Reuse an eligible stored baseline as the reference run of a verification.

Only the reference run is replaced; the candidate always runs fresh. Reuse
requires behavior and quality eligibility (see :mod:`metria.baseline`). When
timing is not eligible, the cold-process performance comparison is withheld
and recipes whose policy gates on timing, serving or memory are refused, so a
reused reference can never make a latency criterion pass. The reused record
keeps its original provenance under ``provenance.baseline`` and the manifest
names the baseline, the families reused and those needing a fresh run.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from .baseline import BaselineError, BaselineIneligible, check_recipe, validate
from .models import RunRecord
from .records import load_run_record, run_record_digest

TIMING_TARGET_PREFIXES = ("performance.", "serving.", "memory.")


def _ineligible(result: Mapping[str, Any]) -> dict[str, list[str]]:
    return {
        name: list(row["reasons"])
        for name, row in result["families"].items()
        if not row["eligible"]
    }


def _check(path: Path, recipe: Any, hardware: Mapping[str, Any]) -> dict[str, Any]:
    result = check_recipe(path, recipe, hardware=hardware)
    reasons = _ineligible(result)
    if "behavior" in reasons or "quality" in reasons:
        raise BaselineIneligible(
            "baseline is not eligible: " + "; ".join(reasons.get("behavior", ()))
        )
    timing_targets = sorted(
        criterion.target
        for criterion in (recipe.policy.criteria if recipe.policy else ())
        if criterion.target.startswith(TIMING_TARGET_PREFIXES)
    )
    if "timing" in reasons and timing_targets:
        raise BaselineIneligible(
            "the policy gates on "
            + ", ".join(timing_targets)
            + " but baseline timing is not eligible: "
            + "; ".join(reasons["timing"])
        )
    return result


def prepare_reuse(
    path: str | Path,
    recipe: Any,
    *,
    hardware: Mapping[str, Any],
    fresh_if_ineligible: bool = False,
) -> tuple[RunRecord | None, dict[str, Any]]:
    """Return the reference record to reuse (or None) and manifest metadata."""

    directory = Path(path)
    try:
        result = _check(directory, recipe, hardware)
    except BaselineIneligible as exc:
        if not fresh_if_ineligible:
            raise
        receipt = validate(directory)
        return None, {
            "baseline_id": receipt["baseline_id"],
            "used": False,
            "reason": str(exc),
            "fresh_paired_run_required_for": [
                "behavior",
                "quality",
                "timing",
                "memory",
            ],
        }
    receipt = validate(directory)
    record = load_run_record(directory / "reference.run.json")
    if run_record_digest(record) != receipt["reference"]["record_digest"]:
        raise BaselineError("baseline reference record digest does not match")
    provenance = {
        **record.provenance,
        "baseline": {
            "baseline_id": receipt["baseline_id"],
            "record_digest": receipt["reference"]["record_digest"],
            "evidence_digest": receipt["reference"]["evidence_digest"],
            "recipe_digest": receipt["source"]["recipe_digest"],
            "created_at": receipt["created_at"],
            "expires_at": receipt["expires_at"],
            "verification": record.provenance.get("verification"),
        },
    }
    return replace(record, provenance=provenance), {
        "baseline_id": receipt["baseline_id"],
        "used": True,
        "age_s": result["age_s"],
        "expires_at": receipt["expires_at"],
        "reused_for": result["reusable"],
        "fresh_paired_run_required_for": result["fresh_paired_run_required_for"],
        "reasons": _ineligible(result),
    }


def reuse_executor(
    base: Callable[..., RunRecord], reference: RunRecord
) -> Callable[..., RunRecord]:
    """Return the stored reference for the first run; execute every other run."""

    def executor(**kwargs: Any) -> RunRecord:
        if kwargs["run_id"] == reference.run_id == "run-0000":
            return reference
        return base(**kwargs)

    return executor


def annotate(manifest: dict[str, Any], info: Mapping[str, Any]) -> None:
    manifest["baseline"] = dict(info)
    if info["used"] and "timing" not in info["reused_for"]:
        manifest["performance"] = {
            "available": False,
            "reason": "the reference was reused from baseline "
            f"{info['baseline_id'][:12]} and its timing is not eligible for reuse",
        }
