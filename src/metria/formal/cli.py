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
    inspect = commands.add_parser("inspect", help="list solver backends and versions")
    inspect.add_argument("--z3", help="path to the z3 executable")
    inspect.add_argument("--cvc5", help="path to the cvc5 executable")
    inspect.add_argument("--json", dest="json_output", action="store_true")
    verify = commands.add_parser(
        "verify", help="discharge one obligation with a pinned SMT solver"
    )
    verify.add_argument("--obligation", type=Path, required=True)
    verify.add_argument(
        "--query", type=Path, required=True, help="SMT-LIB2 negated property"
    )
    verify.add_argument(
        "--assumptions", type=Path, help="SMT-LIB2 assumptions-only query"
    )
    verify.add_argument(
        "--assumption-justification", help="why the domain is non-vacuous"
    )
    verify.add_argument("--profile", choices=("z3", "cvc5"), required=True)
    verify.add_argument("--solver", required=True, help="solver executable path")
    verify.add_argument(
        "--solver-version", required=True, help="pinned version, e.g. 4.13.0"
    )
    verify.add_argument("--timeout", type=int, default=60)
    verify.add_argument("--memory-mb", type=int)
    verify.add_argument(
        "--output", type=Path, required=True, help="new evidence directory"
    )
    gate = commands.add_parser(
        "check-gate", help="model-check the release gate's decision rule"
    )
    gate.add_argument(
        "--output", type=Path, help="new directory for the retained artifact"
    )
    planner = commands.add_parser(
        "plan", help="select formal obligations for a declared change"
    )
    planner.add_argument("--recipe", type=Path, required=True)
    planner.add_argument(
        "--profile", type=Path, required=True, help="trusted release profile"
    )
    planner.add_argument(
        "--bundle", type=Path, help="verification bundle for undeclared differences"
    )
    planner.add_argument(
        "--hint", action="append", default=[], help="advisory changed path (repeatable)"
    )
    planner.add_argument("--json", dest="json_output", action="store_true")
    kv = commands.add_parser(
        "check-kv-cache", help="model-check the single-worker KV-cache model"
    )
    kv.add_argument("--variant", default="correct", help="correct or a faulty variant")
    kv.add_argument("--requests", type=int, default=2)
    kv.add_argument("--blocks", type=int, default=2)
    kv.add_argument("--max-generation", type=int, default=2)
    kv.add_argument("--max-states", type=int, default=500_000)
    kv.add_argument("--output", type=Path, help="new directory for retained evidence")
    kv.add_argument("--json", dest="json_output", action="store_true")


def _plan(args: Any, stdout: TextIO) -> int:
    from ..recipes import load_study_recipe, study_recipe_to_data
    from .planner import declared_changes, explain, plan, undeclared_from_manifest

    recipe = study_recipe_to_data(load_study_recipe(args.recipe))
    undeclared: list[str] = []
    if args.bundle is not None:
        from ..pilot import _read_evidence

        manifest, _ = _read_evidence(args.bundle.resolve())
        undeclared = undeclared_from_manifest(manifest)
    result = plan(
        _read(args.profile),
        declared=declared_changes(recipe),
        undeclared=undeclared,
        advisory_hints=args.hint,
    )
    if args.json_output:
        stdout.write(canonical_json(result) + "\n")
    else:
        stdout.write("\n".join(explain(result)) + "\n")
    return 0 if result["status"] == "ready" else 1


def _check_kv(args: Any, stdout: TextIO) -> int:
    from . import kv_model

    bounds = kv_model.Bounds(
        args.requests, args.blocks, args.max_generation, args.max_states
    )
    report = kv_model.check(args.variant, bounds)
    obligation, result = kv_model.documents(report)
    if args.output is not None:
        if args.output.exists():
            raise FileExistsError("output already exists; choose a new directory")
        args.output.mkdir(parents=True)
        for name, value in (
            ("obligation.json", obligation),
            ("result.json", result),
            ("report.json", report),
        ):
            (args.output / name).write_bytes((canonical_json(value) + "\n").encode())
    if args.json_output:
        stdout.write(canonical_json({"report": report, "result": result}) + "\n")
    else:
        trace = report["counterexample"]
        stdout.write(
            f"{args.variant}: {result['status']} ({report['exploration']}, "
            f"{report['states']} states)\n"
        )
        if trace:
            stdout.write("counterexample: " + " -> ".join(trace) + "\n")
            stdout.write("violated: " + "; ".join(report["violations"]) + "\n")
    return {"PROVED": 0, "COUNTEREXAMPLE": 1}.get(result["status"], 3)


def _inspect(args: Any, stdout: TextIO) -> int:
    from .backends import smtlib

    rows = smtlib.inspect({"z3": args.z3, "cvc5": args.cvc5})
    if args.json_output:
        stdout.write(canonical_json({"backends": rows}) + "\n")
    else:
        for row in rows:
            version = row["version"] or "-"
            stdout.write(
                f"{row['backend']}/{row['profile']}: {row['status']} {version}\n"
            )
    return 0


def _verify(args: Any, stdout: TextIO) -> int:
    from .backends import smtlib

    if args.output.exists():
        raise FileExistsError("output already exists; choose a new directory")
    obligation = validate_obligation(_read(args.obligation))
    query = args.query.read_text(encoding="utf-8")
    assumptions = (
        args.assumptions.read_text(encoding="utf-8") if args.assumptions else None
    )
    args.output.mkdir(parents=True)
    result, record = smtlib.verify(
        obligation,
        query,
        profile=args.profile,
        command=[args.solver],
        pinned_version=args.solver_version,
        workdir=args.output,
        assumptions_text=assumptions,
        timeout_s=args.timeout,
        memory_mb=args.memory_mb,
        justification=args.assumption_justification,
    )
    validate_result(result)
    for name, value in (("result.json", result), ("execution.json", record)):
        (args.output / name).write_text(canonical_json(value) + "\n", encoding="utf-8")
    query_outcome = record["query"]
    reason = query_outcome["reason"] if isinstance(query_outcome, dict) else "-"
    stdout.write(f"{result['status']} ({reason}); evidence in {args.output}\n")
    return 0


def _check_gate(args: Any, stdout: TextIO) -> int:
    from .gate_artifact import build, write_artifact

    report = write_artifact(args.output) if args.output else build()[2]
    verdict = "holds" if report["holds"] else "FAILS"
    where = f"; artifact in {args.output}" if args.output else ""
    stdout.write(f"gate rule {verdict} over {report['states']} states{where}\n")
    return 0 if report["holds"] else 1


def formal_command(args: Any, stdout: TextIO) -> int:
    if args.formal_command == "check-kv-cache":
        return _check_kv(args, stdout)
    if args.formal_command == "check-gate":
        return _check_gate(args, stdout)
    if args.formal_command == "plan":
        return _plan(args, stdout)
    if args.formal_command == "inspect":
        return _inspect(args, stdout)
    if args.formal_command == "verify":
        return _verify(args, stdout)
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
