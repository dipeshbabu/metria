"""Offline diagnosis of a verification bundle: findings, not root causes.

``metria diagnose`` re-validates a saved bundle and summarizes what changed:
trajectory divergence, task-check and paired-quality deltas, distribution
drift, batch invariance, streaming errors, comparison issues and differing
numerics environments. Each finding links to the evidence fields it reads,
lists competing explanations, and carries a status:

* ``observed``: directly measured in this bundle;
* ``unresolved``: consistent with more than one explanation; the bundle alone
  cannot separate them.

(``supported_by_ablation`` is reserved for findings confirmed by a follow-up
experiment; a single bundle never produces it.)

Follow-ups are reviewable one-factor experiment *plans* with a request budget.
Nothing is run, changed or deployed, and no root cause is asserted.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

SCHEMA = "metria.diagnosis.v1"
STATUSES = ("observed", "unresolved", "supported_by_ablation")


def _analysis(manifest: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    for row in manifest.get("analyses", ()):
        if isinstance(row, Mapping) and row.get("name") == name:
            diagnostics = row.get("diagnostics")
            return diagnostics if isinstance(diagnostics, Mapping) else {}
    return {}


def _metric(manifest: Mapping[str, Any], name: str, metric: str) -> Any:
    for row in manifest.get("analyses", ()):
        if isinstance(row, Mapping) and row.get("name") == name:
            value = (row.get("metrics") or {}).get(metric)
            return value.get("value") if isinstance(value, Mapping) else None
    return None


def _finding(
    key: str,
    summary: str,
    evidence: Sequence[str],
    *,
    status: str = "observed",
    competing: Sequence[str] = (),
) -> dict[str, Any]:
    return {
        "id": key,
        "status": status,
        "summary": summary,
        "evidence": list(evidence),
        "competing_explanations": list(competing),
    }


_NOISE = "run-to-run nondeterminism on the same deployment (measure with an A/A run)"

_REPLAY_ALTERNATIVES = {
    "reproduced_in_model": [
        "the runtime may not implement the modelled behaviour (no runtime replay)",
        "the model abstraction may be stricter than the runtime needs",
    ],
    "not_reproduced": [
        "the runtime build does not have the fault",
        "the witness may not exercise the runtime's code path",
    ],
    "inconclusive": ["the runtime could not follow the witness; nothing is claimed"],
    "unsupported": ["no qualified runtime mapping exists for this witness"],
}


def formal_finding(replay: Mapping[str, Any]) -> dict[str, Any]:
    """A finding from a formal counterexample replay (#283).

    Only a reproduction in the runtime's own trace is *observed*; model-only,
    non-reproduced and inconclusive replays stay *unresolved*.
    """

    outcome = replay["outcome"]
    where = "runtime" if replay["harness"] == "reference" else "model"
    summary = (
        f"Formal regression {replay['regression_id']} ({replay['violated']}): "
        f"{outcome.replace('_', ' ')} in the {where} harness. {replay['reason']}."
    )
    observed = outcome == "reproduced_in_runtime"
    return _finding(
        f"formal.{replay['regression_id']}.{replay['harness']}",
        summary,
        [
            f"witness_sha256:{replay['witness_sha256']}",
            "replay.outcome",
            "replay.violations",
        ],
        status="observed" if observed else "unresolved",
        competing=[] if observed else _REPLAY_ALTERNATIVES.get(outcome, []),
    )


def _trajectory(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    divergence = _analysis(manifest, "kv_fidelity.trajectory_match").get("divergence")
    if not isinstance(divergence, Mapping) or not divergence.get("diverged_prompts"):
        return []
    worst = [
        f"{row['category']} {row['diverged_prompts']}/{row['n_prompts']}"
        for row in divergence.get("by_category", ())
        if isinstance(row, Mapping) and row.get("diverged_prompts")
    ]
    return [
        _finding(
            "trajectory_divergence",
            f"{divergence['diverged_prompts']} of {divergence.get('compared_prompts')} "
            f"prompts diverged; earliest at token {divergence.get('earliest_first_divergence')}, "
            f"median {divergence.get('median_first_divergence')}"
            + (f"; by category: {', '.join(worst)}" if worst else ""),
            ["analyses[kv_fidelity.trajectory_match].diagnostics.divergence"],
            status="unresolved",
            competing=[
                "the declared change alters numerics (precision, kernels, batching)",
                _NOISE,
                "an undeclared difference between deployments",
            ],
        )
    ]


def _quality(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    impact = _analysis(manifest, "metria.verification_impact")
    quality = impact.get("quality")
    if not isinstance(quality, Mapping) or quality.get("status") != "available":
        return []
    findings = []
    delta = quality["candidate_passed"] - quality["reference_passed"]
    if delta:
        failed: dict[str, int] = {}
        for row in quality.get("failed_candidate_checks", ()):
            failed[row.get("kind", "?")] = failed.get(row.get("kind", "?"), 0) + 1
        findings.append(
            _finding(
                "task_check_change",
                f"candidate passed {quality['candidate_passed']} and reference "
                f"{quality['reference_passed']} of {quality['check_count_per_role']} checks"
                + (f"; candidate failures by kind: {failed}" if failed else ""),
                ["analyses[metria.verification_impact].diagnostics.quality"],
                status="unresolved" if abs(delta) <= 1 else "observed",
                competing=[
                    _NOISE,
                    "too few checks to separate a small effect from chance",
                ],
            )
        )
    paired = quality.get("paired")
    if isinstance(paired, Mapping) and paired.get("status") == "available":
        lower, upper = paired["interval"]
        if upper < 0:
            verdict, status = (
                "regressed: the whole 95% interval is below zero",
                "observed",
            )
        elif lower > 0:
            verdict, status = (
                "improved: the whole 95% interval is above zero",
                "observed",
            )
        else:
            verdict, status = (
                "inconclusive: the 95% interval includes zero",
                "unresolved",
            )
        findings.append(
            _finding(
                "paired_quality",
                f"paired pass-rate change {paired['pass_rate_delta']:+.3g} over "
                f"{paired['clusters']} prompts [{lower:+.3g}, {upper:+.3g}]; {verdict}",
                ["analyses[metria.verification_impact].diagnostics.quality.paired"],
                status=status,
                competing=[]
                if status == "observed"
                else ["insufficient prompts for precision"],
            )
        )
    return findings


def _drift(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    findings = []
    kld = _metric(manifest, "metria.trajectory_kld", "trajectory_kld_mean")
    if isinstance(kld, (int, float)) and kld > 0:
        findings.append(
            _finding(
                "distribution_drift",
                f"mean top-k KL divergence {kld:.3g} nats (staged approximation)",
                ["analyses[metria.trajectory_kld].metrics.trajectory_kld_mean"],
                status="unresolved",
                competing=["top-k truncation of the distributions", _NOISE],
            )
        )
    invariance = _metric(
        manifest, "metria.batch_invariance", "reference_batch_invariance"
    )
    if isinstance(invariance, (int, float)) and invariance < 1:
        findings.append(
            _finding(
                "batching_nondeterminism",
                f"the reference itself changed output under concurrent load "
                f"(batch invariance {invariance:.3g}): divergence may come from batching, "
                "not the declared change",
                [
                    "analyses[metria.batch_invariance].metrics.reference_batch_invariance"
                ],
            )
        )
    streaming = _analysis(manifest, "metria.streaming_latency").get("candidate")
    if isinstance(streaming, Mapping) and streaming.get("errors"):
        findings.append(
            _finding(
                "streaming_errors",
                f"candidate streaming errors: {dict(streaming['errors'])}",
                ["analyses[metria.streaming_latency].diagnostics.candidate.errors"],
                status="unresolved",
                competing=[
                    "server overload or network faults during the run",
                    "a candidate defect",
                ],
            )
        )
    return findings


def _environment(records: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    left = (records.get("reference") or {}).get("numerics_environment")
    right = (records.get("candidate") or {}).get("numerics_environment")
    if not isinstance(left, Mapping) or not isinstance(right, Mapping):
        return []
    # A flat, allow-listed name -> value mapping (secrets excluded, paths hashed).
    lvars, rvars = dict(left), dict(right)
    changed = sorted(k for k in set(lvars) | set(rvars) if lvars.get(k) != rvars.get(k))
    if not changed:
        return []
    return [
        _finding(
            "numerics_environment",
            "numerics-relevant environment differs: " + ", ".join(changed[:10]),
            ["records.*.observed.numerics_environment"],
            status="unresolved",
            competing=[
                "an intended part of the change",
                "an accidental host difference",
            ],
        )
    ]


def _comparison(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    issues = (manifest.get("comparison") or {}).get("issues") or ()
    gaps = [
        gap
        for record in (manifest.get("records") or {}).values()
        for gap in (record.get("evidence_gaps") or ())
    ]
    findings = []
    if issues:
        dims = sorted(
            {
                str(issue.get("dimension"))
                for issue in issues
                if isinstance(issue, Mapping)
            }
        )
        findings.append(
            _finding(
                "not_comparable",
                "runs differ outside the declared change: " + ", ".join(dims[:10]),
                ["comparison.issues"],
            )
        )
    if gaps:
        findings.append(
            _finding(
                "evidence_gaps",
                "; ".join(sorted(set(gaps))[:5]),
                ["records.*.evidence_gaps"],
            )
        )
    return findings


def _budget(manifest: Mapping[str, Any]) -> int | None:
    divergence = _analysis(manifest, "kv_fidelity.trajectory_match").get("divergence")
    prompts = (
        divergence.get("compared_prompts") if isinstance(divergence, Mapping) else None
    )
    return prompts * 2 if isinstance(prompts, int) else None


def _follow_ups(
    manifest: Mapping[str, Any], findings: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    ids = {finding["id"] for finding in findings}
    budget = _budget(manifest)
    plans = []

    def plan(key: str, purpose: str, change: str, addresses: Sequence[str]) -> None:
        plans.append(
            {
                "id": key,
                "purpose": purpose,
                "one_factor_change": change,
                "addresses": [a for a in addresses if a in ids],
                "estimated_requests": budget,
                "run_by": "you, after review; Metria never runs follow-ups",
            }
        )

    unresolved = {f["id"] for f in findings if f["status"] == "unresolved"}
    if unresolved & {
        "trajectory_divergence",
        "task_check_change",
        "distribution_drift",
        "paired_quality",
    }:
        plan(
            "a_a_baseline",
            "measure run-to-run noise so drift can be separated from the change",
            "none: verify the reference deployment against itself",
            [
                "trajectory_divergence",
                "task_check_change",
                "distribution_drift",
                "paired_quality",
            ],
        )
    change = manifest.get("change") or {}
    declared = [
        key
        for key in sorted(
            set(change.get("reference") or {}) | set(change.get("candidate") or {})
        )
        if (change.get("reference") or {}).get(key)
        != (change.get("candidate") or {}).get(key)
    ]
    if len(declared) > 1:
        for key in declared:
            plan(
                f"isolate_{key}",
                f"attribute the effect to {key} alone",
                f"deploy a candidate that differs from the reference only in {key}",
                ["trajectory_divergence", "task_check_change", "paired_quality"],
            )
    if "numerics_environment" in ids:
        plan(
            "align_environment",
            "rule out the environment difference",
            "rerun with the reference's numerics environment on the candidate",
            ["numerics_environment", "trajectory_divergence"],
        )
    if "batching_nondeterminism" in ids:
        plan(
            "sequential_only",
            "separate batching effects from the declared change",
            "compare with concurrency removed (sequential requests only)",
            ["batching_nondeterminism", "trajectory_divergence"],
        )
    return plans


def diagnose(bundle: str | Path) -> dict[str, Any]:
    from .pilot import _read_evidence

    directory = Path(bundle).resolve()
    manifest, hashes = _read_evidence(directory)
    records = {}
    for role in ("reference", "candidate"):
        raw = json.loads((directory / f"{role}.run.json").read_text(encoding="utf-8"))
        records[role] = (raw.get("record") or {}).get("observed") or {}
    findings = [
        *_comparison(manifest),
        *_trajectory(manifest),
        *_quality(manifest),
        *_drift(manifest),
        *_environment(records),
    ]
    return {
        "schema": SCHEMA,
        "bundle_files_sha256": hashes,
        "verdict": manifest.get("verdict"),
        "scope": manifest.get("scope"),
        "fixture_only": bool(manifest.get("fixture_only")),
        "findings": findings,
        "follow_ups": _follow_ups(manifest, findings),
        "limitations": "Findings describe this bundle only. Competing explanations "
        "are not ruled out until a follow-up experiment separates them; no root "
        "cause is asserted and nothing is run.",
    }


def render(report: Mapping[str, Any]) -> str:
    lines = [f"# Diagnosis ({report['verdict']}, {report['scope']})", ""]
    if report["fixture_only"]:
        lines += ["_Synthetic demo evidence: proves nothing about any runtime._", ""]
    if not report["findings"]:
        lines.append("No differences were found to diagnose.")
    for finding in report["findings"]:
        lines.append(f"- [{finding['status']}] {finding['summary']}")
        for other in finding["competing_explanations"]:
            lines.append(f"    - or: {other}")
    if report["follow_ups"]:
        lines += ["", "## Follow-up plans (not run)", ""]
        for plan in report["follow_ups"]:
            budget = plan["estimated_requests"]
            cost = f" (~{budget} requests)" if budget else ""
            lines.append(f"- {plan['purpose']}: {plan['one_factor_change']}{cost}")
    lines += ["", report["limitations"]]
    return "\n".join(lines) + "\n"


def add_diagnose_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "diagnose", help="summarize findings and plan follow-ups for a bundle (offline)"
    )
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--json", dest="json_output", action="store_true")
    parser.add_argument(
        "--recipe", type=Path, help="recipe that produced the bundle (for follow-ups)"
    )
    parser.add_argument(
        "--emit-follow-ups",
        type=Path,
        help="new directory for reviewable one-factor follow-up recipes (never run)",
    )
    parser.add_argument(
        "--formal-replay",
        type=Path,
        action="append",
        default=[],
        help="metria.formal_replay.v1 report to include (repeatable)",
    )


def diagnose_command(args: Any, stdout: TextIO) -> int:
    if args.emit_follow_ups is not None:
        if args.recipe is None:
            raise ValueError("--emit-follow-ups needs --recipe")
        from .follow_up_recipes import emit

        lineage = emit(args.bundle, args.recipe, args.emit_follow_ups)
        for row in lineage["follow_ups"]:
            detail = row.get("recipe_file") or row.get("reason")
            stdout.write(f"{row['status']:<9} {row['id']}: {detail}\n")
        stdout.write(
            f"Review the recipes in {args.emit_follow_ups}; Metria never runs them.\n"
        )
        return 0
    report = diagnose(args.bundle)
    for path in args.formal_replay:
        replay = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(replay, dict)
            or replay.get("schema") != "metria.formal_replay.v1"
        ):
            raise ValueError(f"{path} is not a metria.formal_replay.v1 report")
        report["findings"].append(formal_finding(replay))
    if args.json_output:
        stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    else:
        stdout.write(render(report))
    return 0
