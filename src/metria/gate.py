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
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from .models import RunRecord
from .verification_schema import ENDPOINT_SCOPE, VERIFICATION_ROLES

SCHEMA = "metria.gate.v1"
MODES = ("promotion", "verification")
_ELIGIBLE = {"promotion": {"PASS"}, "verification": {"PASS", "VERIFIED"}}
_FACT_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,127}")


def _load(
    bundle: Path,
) -> tuple[dict[str, Any] | None, dict[str, str], dict[str, RunRecord], str | None]:
    from .pilot import _read_evidence_and_records

    if not (bundle / "verification.json").is_file():
        return None, {}, {}, "no complete verification bundle was published"
    try:
        manifest, hashes, records = _read_evidence_and_records(bundle.resolve())
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        OverflowError,
    ):
        return None, {}, {}, "verification bundle failed validation"
    return manifest, hashes, records, None


def _collector_fact_names(names: Sequence[str]) -> tuple[str, ...]:
    if (
        isinstance(names, (str, bytes))
        or not isinstance(names, Sequence)
        or len(names) > 64
        or any(
            not isinstance(name, str) or not _FACT_NAME.fullmatch(name)
            for name in names
        )
        or len(set(names)) != len(names)
    ):
        raise ValueError(
            "collector fact requirements need up to 64 distinct fact names"
        )
    return tuple(sorted(names))


def _collector_evidence(
    manifest: Mapping[str, Any],
    records: Mapping[str, RunRecord],
    facts: tuple[str, ...],
) -> dict[str, Any]:
    if manifest.get("scope") != ENDPOINT_SCOPE:
        return {}
    result = {}
    for role in VERIFICATION_ROLES:
        record = records[role]
        collector = record.observed.get("collector")
        claimed = record.observed.get("identity_authority") == "claimed"
        observed = (
            record.requested.runtime.get("name") == "openai_endpoint"
            and record.requested.runtime.get("collector") is not None
            and isinstance(collector, Mapping)
            and collector.get("authority") == "collector_observed"
            and collector.get("verified") is True
            and collector.get("stable") is True
            and isinstance(collector.get("facts"), Mapping)
            and not _has_collector_gap(record)
        )
        available = (
            collector.get("facts")
            if observed and isinstance(collector, Mapping)
            else None
        )
        result[role] = {
            "authority": "collector_observed"
            if observed
            else "claimed"
            if claimed
            else "unavailable",
            "missing_required_facts": [
                name
                for name in facts
                if not isinstance(available, Mapping) or available.get(name) is None
            ],
        }
    return result


def _has_collector_gap(record: RunRecord) -> bool:
    from .verification_endpoint_trust import collector_gaps

    try:
        return bool(collector_gaps(record))
    except (TypeError, ValueError):
        return True


def _collector_reasons(evidence: Mapping[str, Any]) -> list[str]:
    if not evidence:
        return ["collector requirements need a remote endpoint comparison"]
    return [
        reason
        for role, record in evidence.items()
        for reason in (
            [f"{role} requires verified, stable host collector evidence"]
            if record["authority"] != "collector_observed"
            else [
                f"{role} collector fact unavailable: {name}"
                for name in record["missing_required_facts"]
            ]
        )
    ]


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
    criteria = (manifest.get("policy") or {}).get("criteria", ())
    if verdict in _ELIGIBLE[mode]:
        lifecycle = manifest.get("lifecycle") or {}
        if (
            manifest.get("comparison_status") != "VALID"
            or lifecycle.get("status") != "completed"
            or not all(
                manifest["records"][role].get("status") == "completed"
                for role in VERIFICATION_ROLES
            )
            or manifest.get("exit_code") != 0
        ):
            reasons.append(
                "eligible verdict requires a valid, completed comparison and exit 0"
            )
    if verdict == "PASS":
        if manifest.get("acceptance_policy_evaluated") is not True:
            reasons.append("the policy was not evaluated")
        elif manifest.get("policy_status") != "PASS" or not criteria:
            reasons.append("PASS requires a passing policy with evaluated criteria")
    for criterion in criteria:
        if criterion.get("result") != "PASS":
            target = criterion["criterion"]["target"]
            reasons.append(f"policy target {target}: {criterion.get('result')}")
    return reasons


def evaluate_gate(
    bundle: str | Path,
    mode: str = "promotion",
    *,
    expected_exit: int | None = None,
    require_collector: bool = False,
    required_facts: Sequence[str] = (),
    formal_policy: Mapping[str, Any] | None = None,
    formal_evidence: Path | None = None,
    require_formal_policy: bool = False,
    now: datetime | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Return the gate decision and the validated manifest (if any).

    With a trusted ``formal_policy`` every mandatory obligation must be
    satisfied in every mode; without one the decision is unchanged unless
    ``require_formal_policy`` is set.
    """

    decision, manifest, records = _empirical_gate(
        bundle, mode, expected_exit, require_collector, required_facts
    )
    if formal_policy is None and not require_formal_policy:
        return decision, manifest
    from .formal.gate_policy import apply_formal, validate_policy
    from .records import run_record_to_data

    candidate = records.get("candidate")
    record = None
    if candidate is not None:
        data = run_record_to_data(candidate)
        record = data.get("record", data)
    return (
        apply_formal(
            decision,
            record=record,
            policy=None if formal_policy is None else validate_policy(formal_policy),
            evidence_dir=formal_evidence,
            require_policy=require_formal_policy,
            now=now or datetime.now(timezone.utc),
        ),
        manifest,
    )


def _empirical_gate(
    bundle: str | Path,
    mode: str,
    expected_exit: int | None,
    require_collector: bool,
    required_facts: Sequence[str],
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, RunRecord]]:

    if mode not in MODES:
        raise ValueError(f"gate mode must be one of {', '.join(MODES)}")
    if not isinstance(require_collector, bool):
        raise ValueError("require_collector must be a boolean")
    facts = _collector_fact_names(required_facts)
    required = require_collector or bool(facts)
    policy = {"require_collector": required, "required_facts": list(facts)}
    manifest, hashes, records, error = _load(Path(bundle))
    if manifest is None:
        decision = {
            "schema": SCHEMA,
            "mode": mode,
            "decision": "BLOCKED",
            "eligible": False,
            "verdict": None,
            "reasons": [error],
            "files_sha256": {},
            "collector_requirements": policy,
            "endpoint_evidence": {},
        }
        return decision, None, {}
    reasons = _block_reasons(manifest, mode, expected_exit)
    evidence = _collector_evidence(manifest, records, facts)
    if required:
        reasons.extend(_collector_reasons(evidence))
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
        "collector_requirements": policy,
        "endpoint_evidence": evidence,
    }
    return decision, manifest, records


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


def _evidence_lines(
    manifest: Mapping[str, Any], endpoint_evidence: Mapping[str, Any]
) -> list[str]:
    lines = []
    for role, record in sorted((manifest.get("records") or {}).items()):
        lines.append(f"- {role}: {_cell(record.get('status'))}")
        if role in endpoint_evidence:
            lines.append(
                f"  - endpoint identity: `{endpoint_evidence[role]['authority']}`"
            )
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
        *_evidence_lines(manifest, decision.get("endpoint_evidence", {})),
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
    gate.add_argument(
        "--summary-file", type=Path, help="write a new Markdown summary file"
    )
    gate.add_argument("--decision-output", type=Path, help="write the JSON decision")
    gate.add_argument("--json", dest="json_output", action="store_true")
    report = subparsers.add_parser(
        "report", help="render a concise summary of a verification bundle"
    )
    report.add_argument("bundle", type=Path)
    report.add_argument("--mode", choices=MODES, default="promotion")
    report.add_argument("--format", choices=("markdown", "json"), default="markdown")
    for parser in (gate, report):
        parser.add_argument(
            "--require-collector",
            action="store_true",
            help="require both endpoint runs to retain verified, stable host collector evidence",
        )
        parser.add_argument(
            "--require-fact",
            action="append",
            default=[],
            metavar="NAME",
            help="require a named collector fact on both endpoints (repeatable)",
        )
        parser.add_argument(
            "--formal-policy",
            type=Path,
            help="trusted metria.formal_policy.v1 (never supplied by the candidate)",
        )
        parser.add_argument(
            "--formal-evidence",
            type=Path,
            help="directory of formal results and receipts",
        )
        parser.add_argument(
            "--require-formal-policy",
            action="store_true",
            help="block unless a trusted formal policy is supplied",
        )


def _formal_policy(path: Path | None) -> Any:
    if path is None:
        return None
    from .formal.contracts import load_document

    return load_document(path.read_text(encoding="utf-8"))


def gate_command(args: Any, stdout: TextIO) -> int:
    decision, manifest = evaluate_gate(
        args.bundle,
        args.mode,
        expected_exit=getattr(args, "expect_exit", None),
        require_collector=args.require_collector,
        required_facts=args.require_fact,
        formal_policy=_formal_policy(args.formal_policy),
        formal_evidence=args.formal_evidence,
        require_formal_policy=args.require_formal_policy,
    )
    if args.command == "report":
        if args.format == "json":
            stdout.write(json.dumps(decision, indent=2, sort_keys=True) + "\n")
        else:
            stdout.write(render_summary(decision, manifest))
        return 0
    summary = render_summary(decision, manifest)
    if args.summary_file is not None:
        from .verification import _write_atomic

        _write_atomic(args.summary_file, summary)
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
