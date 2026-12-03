"""Release gate decisions and concise CI summaries from canonical bundles.

``metria gate`` re-validates a verification bundle from its files (record
digests and the exact report rendering), then decides whether it permits
promotion. In ``promotion`` mode only an explicit policy ``PASS`` is eligible:
``VERIFIED`` without an evaluated policy is evidence, not approval. In
``verification`` mode ``VERIFIED`` is also accepted. A missing, partial,
forged or synthetic bundle, and every other verdict, is blocked. The gate
never promotes anything itself; it only reports eligibility for an external,
explicit promotion step.

``metria report`` renders the same concise Markdown summary offline. Summaries
contain verdicts, controls, policy targets, metric values and coverage, never
prompts, generated text or configuration values.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TextIO

SCHEMA = "metria.gate.v1"
MODES = ("promotion", "verification")
_ELIGIBLE = {"promotion": {"PASS"}, "verification": {"PASS", "VERIFIED"}}


def _load(bundle: Path) -> tuple[dict[str, Any] | None, dict[str, str], str | None]:
    from .pilot import _read_evidence

    if not (bundle / "verification.json").is_file():
        return None, {}, "no complete verification bundle was published"
    try:
        manifest, hashes = _read_evidence(bundle.resolve())
    except (OSError, ValueError, KeyError, TypeError, UnicodeDecodeError) as exc:
        return None, {}, f"verification bundle failed validation: {exc}"
    return manifest, hashes, None


def _block_reasons(
    manifest: Mapping[str, Any], mode: str, expected_exit: int | None
) -> list[str]:
    reasons = []
    verdict = manifest.get("verdict")
    if expected_exit is not None and manifest.get("exit_code") != expected_exit:
        reasons.append(
            f"verifier exited {expected_exit} but the bundle records "
            f"{manifest.get('exit_code')}"
        )
    if manifest.get("fixture_only"):
        reasons.append("the bundle is synthetic demo evidence")
    if verdict == "VERIFIED" and mode == "promotion":
        reasons.append(
            "VERIFIED without an evaluated policy is not approval; "
            "add an explicit policy"
        )
    elif verdict not in _ELIGIBLE[mode]:
        reasons.append(f"verdict is {verdict}")
    if mode == "promotion" and verdict == "PASS":
        if not manifest.get("acceptance_policy_evaluated"):
            reasons.append("the policy was not evaluated")
    for criterion in (manifest.get("policy") or {}).get("criteria", ()):
        if criterion.get("result") != "PASS":
            target = criterion["criterion"]["target"]
            reasons.append(f"policy target {target}: {criterion.get('result')}")
    return reasons


def evaluate_gate(
    bundle: str | Path, mode: str = "promotion", *, expected_exit: int | None = None
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Return the gate decision and the validated manifest (if any)."""

    if mode not in MODES:
        raise ValueError(f"gate mode must be one of {', '.join(MODES)}")
    manifest, hashes, error = _load(Path(bundle))
    if manifest is None:
        decision = {
            "schema": SCHEMA,
            "mode": mode,
            "decision": "BLOCKED",
            "eligible": False,
            "verdict": None,
            "reasons": [error],
            "files_sha256": {},
        }
        return decision, None
    reasons = _block_reasons(manifest, mode, expected_exit)
    decision = {
        "schema": SCHEMA,
        "mode": mode,
        "decision": "BLOCKED" if reasons else "ELIGIBLE",
        "eligible": not reasons,
        "verdict": manifest.get("verdict"),
        "policy_status": manifest.get("policy_status"),
        "comparison_status": manifest.get("comparison_status"),
        "scope": manifest.get("scope"),
        "recipe_digest": manifest.get("recipe_digest"),
        "reasons": reasons,
        "files_sha256": hashes,
    }
    return decision, manifest


def _cell(value: Any) -> str:
    if isinstance(value, float):
        text = f"{value:.6g}"
    elif value is None:
        text = "-"
    else:
        text = str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _threshold(criterion: Mapping[str, Any]) -> str:
    parts = []
    if "min" in criterion:
        parts.append(f">= {_cell(criterion['min'])}")
    if "max" in criterion:
        parts.append(f"<= {_cell(criterion['max'])}")
    return " and ".join(parts) or "-"


def _policy_lines(manifest: Mapping[str, Any]) -> list[str]:
    criteria = (manifest.get("policy") or {}).get("criteria", ())
    if not criteria:
        return ["No policy was evaluated."]
    lines = [
        "| Target | Threshold | Observed | Coverage | Result |",
        "|---|---|---|---|---|",
    ]
    for row in criteria:
        criterion = row["criterion"]
        coverage = (row.get("observed_source") or {}).get("coverage")
        lines.append(
            f"| `{_cell(criterion['target'])}` | {_threshold(criterion)} | "
            f"{_cell(row.get('observed_value'))} | {_cell(coverage)} | "
            f"{_cell(row.get('result'))} |"
        )
    return lines


def _analysis_lines(manifest: Mapping[str, Any]) -> list[str]:
    lines = []
    for analysis in manifest.get("analyses", ()):
        metrics = analysis.get("metrics") or {}
        shown = [
            f"{name} {_cell(metric.get('value'))}"
            + (
                f" (coverage {_cell(metric['coverage'])})"
                if metric.get("coverage") is not None
                else ""
            )
            for name, metric in sorted(metrics.items())
            if isinstance(metric, Mapping)
        ][:6]
        lines.append(
            f"- `{_cell(analysis.get('name'))}` {_cell(analysis.get('status'))}"
            + (": " + "; ".join(shown) if shown else "")
        )
    return lines or ["- none"]


def _evidence_lines(manifest: Mapping[str, Any]) -> list[str]:
    lines = []
    for role, record in sorted((manifest.get("records") or {}).items()):
        authority = (record.get("observed") or {}).get("identity_authority")
        suffix = f", identity {authority}" if authority else ""
        lines.append(f"- {role}: {_cell(record.get('status'))}{suffix}")
        for gap in record.get("evidence_gaps", ()):
            lines.append(f"  - gap: {_cell(gap)}")
    for control in manifest.get("controls", ()):
        lines.append(
            f"- control `{_cell(control['dimension'])}`: {_cell(control['status'])}"
        )
    baseline = manifest.get("baseline")
    if baseline:
        state = "reused" if baseline.get("used") else "not used"
        lines.append(f"- reference baseline `{baseline['baseline_id'][:12]}`: {state}")
    return lines


def render_summary(
    decision: Mapping[str, Any], manifest: Mapping[str, Any] | None
) -> str:
    """Concise Markdown for a CI job summary or pull request comment."""

    lines = [
        f"## Metria gate: {decision['decision']} ({decision['mode']})",
        "",
    ]
    for reason in decision["reasons"]:
        lines.append(f"- {_cell(reason)}")
    if decision["reasons"]:
        lines.append("")
    if manifest is None:
        lines.append(
            "No validated evidence is available. Inspect the verifier step and any "
            "retained run records."
        )
        return "\n".join(lines) + "\n"
    lines += [
        f"**Verdict:** {_cell(manifest.get('verdict'))} | "
        f"policy {_cell(manifest.get('policy_status'))} | "
        f"comparison {_cell(manifest.get('comparison_status'))}",
        "",
        f"Scope `{_cell(manifest.get('scope'))}` | recipe "
        f"`{_cell(str(manifest.get('recipe_digest'))[:16])}`",
        "",
        "### Change",
        "",
        *(
            f"- {_cell(key)}: {_cell(value)}"
            for key, value in sorted((manifest.get("change") or {}).items())
            if not isinstance(value, (Mapping, list))
        ),
        "",
        "### Policy",
        "",
        *_policy_lines(manifest),
        "",
        "### Analyses",
        "",
        *_analysis_lines(manifest),
        "",
        "### Evidence",
        "",
        *_evidence_lines(manifest),
        "",
    ]
    if manifest.get("fixture_only"):
        lines.append("_Synthetic demo evidence: proves nothing about any runtime._")
    lines.append(
        "Eligibility is not deployment. Promotion is a separate, explicit step."
    )
    return "\n".join(lines) + "\n"


def add_gate_parsers(subparsers: Any) -> None:
    gate = subparsers.add_parser(
        "gate", help="decide release eligibility from a verification bundle"
    )
    gate.add_argument("bundle", type=Path, help="verification output directory")
    gate.add_argument("--mode", choices=MODES, default="promotion")
    gate.add_argument(
        "--expect-exit",
        type=int,
        help="the verifier's exit status; a mismatch with the bundle blocks",
    )
    gate.add_argument("--summary", type=Path, help="append Markdown summary here")
    gate.add_argument("--decision-output", type=Path, help="write the JSON decision")
    gate.add_argument("--json", dest="json_output", action="store_true")
    report = subparsers.add_parser(
        "report", help="render a concise summary of a verification bundle"
    )
    report.add_argument("bundle", type=Path)
    report.add_argument("--mode", choices=MODES, default="promotion")
    report.add_argument("--format", choices=("markdown", "json"), default="markdown")


def gate_command(args: Any, stdout: TextIO) -> int:
    decision, manifest = evaluate_gate(
        args.bundle,
        args.mode,
        expected_exit=getattr(args, "expect_exit", None),
    )
    if args.command == "report":
        if args.format == "json":
            stdout.write(json.dumps(decision, indent=2, sort_keys=True) + "\n")
        else:
            stdout.write(render_summary(decision, manifest))
        return 0
    summary = render_summary(decision, manifest)
    if args.summary is not None:
        with args.summary.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(summary + "\n")
    if args.decision_output is not None:
        with args.decision_output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(decision, indent=2, sort_keys=True) + "\n")
    if args.json_output:
        stdout.write(json.dumps(decision, sort_keys=True) + "\n")
    else:
        stdout.write(summary)
    return 0 if decision["eligible"] else 1
