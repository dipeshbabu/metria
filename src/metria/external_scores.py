"""Trusted external evaluator scores bound to a verification bundle (#247 step 3).

Some quality judgements (a human review, a domain grader, a separately
qualified model judge) cannot be expressed as deterministic task checks.
Metria does not run such evaluators. Instead it accepts their **precomputed**
results as data and checks how far they can be trusted:

* the scores file (``metria.external_scores.v1``) names its evaluator, a
  pinned version and free-text provenance. The evaluator must appear in a
  **trusted** allowlist (``metria.trusted_evaluators.v1``) that the release
  owner supplies, never the candidate;
* every score is bound to one output: ``(role, prompt_id, output_sha256)``.
  The digest must equal the output digest Metria retained in the bundle's
  task-check evidence, so scores for other, edited or regenerated outputs
  are rejected;
* every retained output must be scored exactly once. Missing, duplicate,
  extra or mismatched scores make the result ``invalid`` rather than being
  dropped;
* the bundle itself is re-validated first.

Nothing in a scores file is executed. The result reports reference and
candidate pass rates and paired regressions per prompt. It is evidence about
the evaluator's judgement on these outputs, not a universal quality score,
and its trust is exactly that of the allowlisted evaluator.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TextIO

SCHEMA = "metria.external_scores.v1"
TRUST_SCHEMA = "metria.trusted_evaluators.v1"
RESULT_SCHEMA = "metria.external_scores_check.v1"
_DIGEST = re.compile(r"[0-9a-f]{64}")
_MAX_SCORES = 100_000
ROLES = ("reference", "candidate")


class ExternalScoresError(ValueError):
    """A scores or trust file is malformed."""


def _text(row: Mapping[str, Any], key: str, where: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value or len(value) > 200:
        raise ExternalScoresError(f"{where}.{key} must be a non-empty string")
    return value


def validate_scores(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping) or value.get("schema") != SCHEMA:
        raise ExternalScoresError(f"scores schema must be {SCHEMA}")
    if set(value) != {"schema", "evaluator", "provenance", "scores"}:
        raise ExternalScoresError(
            "scores take schema, evaluator, provenance and scores"
        )
    evaluator = value["evaluator"]
    if not isinstance(evaluator, Mapping) or set(evaluator) != {"name", "version"}:
        raise ExternalScoresError("evaluator takes exactly name and version")
    if not isinstance(value["provenance"], str) or len(value["provenance"]) > 2000:
        raise ExternalScoresError("provenance must be text of at most 2000 characters")
    scores = value["scores"]
    if not isinstance(scores, list) or not 0 < len(scores) <= _MAX_SCORES:
        raise ExternalScoresError(
            f"scores must be a list of 1 to {_MAX_SCORES} entries"
        )
    rows = []
    for index, row in enumerate(scores):
        where = f"scores[{index}]"
        if not isinstance(row, Mapping) or set(row) - {
            "role",
            "prompt_id",
            "output_sha256",
            "passed",
            "score",
        }:
            raise ExternalScoresError(f"{where} has unknown or missing fields")
        if row.get("role") not in ROLES:
            raise ExternalScoresError(f"{where}.role must be reference or candidate")
        digest = row.get("output_sha256")
        if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
            raise ExternalScoresError(f"{where}.output_sha256 must be a SHA-256")
        if not isinstance(row.get("passed"), bool):
            raise ExternalScoresError(f"{where}.passed must be a boolean")
        score = row.get("score")
        if score is not None and (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or score != score
        ):
            raise ExternalScoresError(f"{where}.score must be a finite number or null")
        rows.append(
            {
                "role": row["role"],
                "prompt_id": _text(row, "prompt_id", where),
                "output_sha256": digest,
                "passed": row["passed"],
            }
        )
    return {
        "evaluator": {
            "name": _text(evaluator, "name", "evaluator"),
            "version": _text(evaluator, "version", "evaluator"),
        },
        "provenance": value["provenance"],
        "scores": rows,
    }


def validate_trust(value: Any) -> set[tuple[str, str]]:
    if not isinstance(value, Mapping) or value.get("schema") != TRUST_SCHEMA:
        raise ExternalScoresError(f"trusted evaluators schema must be {TRUST_SCHEMA}")
    entries = value.get("evaluators")
    if not isinstance(entries, list) or not entries:
        raise ExternalScoresError("trusted evaluators must list at least one evaluator")
    trusted = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping) or set(entry) != {"name", "version"}:
            raise ExternalScoresError(
                f"evaluators[{index}] takes exactly name and version"
            )
        trusted.add(
            (
                _text(entry, "name", f"evaluators[{index}]"),
                _text(entry, "version", f"evaluators[{index}]"),
            )
        )
    return trusted


def _outputs(bundle: Path) -> tuple[dict[str, str], dict[tuple[str, str], str]]:
    """Bundle file hashes and the retained output digest per (role, prompt)."""

    from .measurements.verification_impact import _quality
    from .pilot import _read_evidence_and_records

    _, hashes, records = _read_evidence_and_records(bundle.resolve())
    outputs: dict[tuple[str, str], str] = {}
    for role in ROLES:
        quality = _quality(records[role])
        if quality is None:
            raise ExternalScoresError(
                f"the {role} run retained no complete task-check outputs"
            )
        for row in quality["checks"]:
            outputs[(role, str(row["prompt_id"]))] = str(row["output_sha256"])
    return hashes, outputs


def check(bundle: str | Path, scores: Any, trust: Any) -> dict[str, Any]:
    """Bind external scores to a bundle; returns a ``external_scores_check`` report."""

    hashes, outputs = _outputs(Path(bundle))
    parsed = validate_scores(scores)
    trusted = validate_trust(trust)
    evaluator = parsed["evaluator"]
    problems: list[str] = []
    if (evaluator["name"], evaluator["version"]) not in trusted:
        problems.append(
            f"evaluator {evaluator['name']} {evaluator['version']} is not trusted"
        )
    seen: dict[tuple[str, str], bool] = {}
    for row in parsed["scores"]:
        key = (row["role"], row["prompt_id"])
        if key in seen:
            problems.append(f"duplicate score for {row['role']} {row['prompt_id']}")
            continue
        expected = outputs.get(key)
        if expected is None:
            problems.append(
                f"no retained {row['role']} output for prompt {row['prompt_id']}"
            )
        elif expected != row["output_sha256"]:
            problems.append(
                f"{row['role']} {row['prompt_id']} was scored on a different output"
            )
        seen[key] = row["passed"]
    missing = sorted(set(outputs) - set(seen))
    if missing:
        problems.append(f"{len(missing)} retained outputs have no score")
    report: dict[str, Any] = {
        "schema": RESULT_SCHEMA,
        "bundle_files_sha256": hashes,
        "evaluator": evaluator,
        "provenance": parsed["provenance"],
        "status": "invalid" if problems else "valid",
        "problems": problems[:50],
        "trust": "the allowlisted evaluator's judgement on these exact outputs",
    }
    if problems:
        return report
    prompts = sorted({prompt for _, prompt in outputs})
    rates = {
        role: sum(seen[(role, p)] for p in prompts) / len(prompts) for role in ROLES
    }
    regressions = sum(
        seen[("reference", p)] and not seen[("candidate", p)] for p in prompts
    )
    improvements = sum(
        seen[("candidate", p)] and not seen[("reference", p)] for p in prompts
    )
    report.update(
        {
            "outputs_per_role": len(prompts),
            "reference_pass_rate": rates["reference"],
            "candidate_pass_rate": rates["candidate"],
            "regressions": regressions,
            "improvements": improvements,
        }
    )
    return report


def add_external_scores_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "external-scores",
        help="bind trusted precomputed evaluator scores to a bundle (never runs evaluators)",
    )
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument(
        "--trusted", type=Path, required=True, help="trusted evaluators allowlist"
    )
    parser.add_argument("--min-candidate-pass-rate", type=float)
    parser.add_argument("--max-regressions", type=int)
    parser.add_argument("--json", dest="json_output", action="store_true")


def external_scores_command(args: Any, stdout: TextIO) -> int:
    def read(path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8"))

    report = check(args.bundle, read(args.scores), read(args.trusted))
    failures = []
    if report["status"] == "valid":
        floor = args.min_candidate_pass_rate
        if floor is not None and report["candidate_pass_rate"] < floor:
            failures.append(
                f"candidate pass rate {report['candidate_pass_rate']:.3f} < {floor:g}"
            )
        cap = args.max_regressions
        if cap is not None and report["regressions"] > cap:
            failures.append(f"{report['regressions']} regressions > {cap}")
    report["threshold_failures"] = failures
    if args.json_output:
        stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    elif report["status"] == "invalid":
        stdout.write(
            "external scores: INVALID\n"
            + "".join(f"- {p}\n" for p in report["problems"])
        )
    else:
        stdout.write(
            f"external scores: candidate {report['candidate_pass_rate']:.3f}, reference "
            f"{report['reference_pass_rate']:.3f}, {report['regressions']} regressions "
            f"({report['evaluator']['name']} {report['evaluator']['version']})\n"
        )
        for failure in failures:
            stdout.write(f"- {failure}\n")
    if report["status"] == "invalid":
        return 3
    return 1 if failures else 0
