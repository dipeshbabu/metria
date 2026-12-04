"""``metria formal``: validate formal documents and check requirements."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TextIO

from .contracts import (
    OBLIGATION_SCHEMA,
    REQUIREMENT_SCHEMA,
    RESULT_SCHEMA,
    FormalContractError,
    canonical_json,
    load_document,
    obligation_digest,
    project,
    satisfies,
    validate_obligation,
    validate_requirement,
    validate_result,
)

_VALIDATORS = {
    OBLIGATION_SCHEMA: validate_obligation,
    RESULT_SCHEMA: validate_result,
    REQUIREMENT_SCHEMA: validate_requirement,
}


def _read(path: Path) -> Any:
    return load_document(path.read_text(encoding="utf-8"))


def add_formal_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "formal", help="validate formal obligations and results (staged)"
    )
    commands = parser.add_subparsers(dest="formal_command", required=True)
    check = commands.add_parser("validate", help="validate one formal document")
    check.add_argument("document", type=Path)
    satisfied = commands.add_parser(
        "check", help="decide whether a result discharges an obligation"
    )
    for name in ("requirement", "obligation", "result"):
        satisfied.add_argument("--" + name, type=Path, required=True)
    satisfied.add_argument("--json", dest="json_output", action="store_true")


def formal_command(args: Any, stdout: TextIO) -> int:
    if args.formal_command == "validate":
        document = _read(args.document)
        schema = document.get("schema") if isinstance(document, dict) else None
        validator = _VALIDATORS.get(schema) if isinstance(schema, str) else None
        if validator is None:
            raise FormalContractError(
                "unknown formal document schema; expected one of "
                + ", ".join(sorted(_VALIDATORS))
            )
        normalized = validator(document)
        stdout.write(f"valid {schema}\n")
        if schema == OBLIGATION_SCHEMA:
            stdout.write(f"obligation_sha256 {obligation_digest(normalized)}\n")
        return 0
    requirement = _read(args.requirement)
    obligation = _read(args.obligation)
    result = _read(args.result)
    ok, reasons = satisfies(requirement, obligation, result)
    if args.json_output:
        stdout.write(canonical_json({"satisfied": ok, "reasons": reasons}) + "\n")
    else:
        stdout.write(
            project(
                [
                    (
                        validate_obligation(obligation),
                        validate_result(result),
                        ok,
                        reasons,
                    )
                ]
            )
        )
    return 0 if ok else 1
