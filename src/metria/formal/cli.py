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
    for add in (
        _add_kv_parsers,
        _add_counterexample_parsers,
        _add_numeric_parser,
        _add_greedy_parsers,
        _add_kernel_parsers,
        _add_speculative_parser,
        _add_scheduler_parser,
        _add_distributed_parser,
        _add_qualification_parser,
        _add_requirements_parser,
    ):
        add(commands)


def _add_requirements_parser(commands: Any) -> None:
    check = commands.add_parser(
        "requirements",
        help="check formal evidence against a trusted policy (never a promotion)",
    )
    check.add_argument(
        "--policy", type=Path, required=True, help="trusted formal policy"
    )
    check.add_argument(
        "--evidence", type=Path, required=True, help="formal evidence directory"
    )
    check.add_argument(
        "--summary-file", type=Path, help="write a redacted Markdown summary"
    )
    check.add_argument("--json", dest="json_output", action="store_true")


def _requirements(args: Any, stdout: TextIO) -> int:
    from datetime import datetime, timezone

    from . import gate_policy

    policy = gate_policy.validate_policy(_read(args.policy))
    evidence = gate_policy.load_evidence(args.evidence)
    rows = gate_policy.resolve(
        policy, evidence, record=None, now=datetime.now(timezone.utc)
    )
    facts = gate_policy.Facts(
        True, True, True, "promotion", tuple(r["outcome"] for r in rows)
    )
    satisfied, _ = gate_policy.decide(facts)
    report: dict[str, Any] = {
        "schema": "metria.formal_requirements_check.v1",
        "formal_requirements": "satisfied" if satisfied else "blocked",
        "scope": "formal requirements only; promotion still requires metria gate "
        "with validated empirical evidence",
        "obligations": rows,
    }
    lines = [
        f"# Formal requirements: {report['formal_requirements'].upper()}",
        "",
        "| Obligation | Outcome | Reasons |",
        "|---|---|---|",
    ]
    for row in rows:
        reasons = "; ".join(row["reasons"]).replace("|", "/") or "-"
        lines.append(f"| `{row['obligation_id']}` | {row['outcome']} | {reasons} |")
    lines += ["", report["scope"] + "."]
    if args.summary_file is not None:
        args.summary_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if args.json_output:
        stdout.write(canonical_json(report) + "\n")
    else:
        stdout.write("\n".join(lines) + "\n")
    return 0 if satisfied else 1


def _add_qualification_parser(commands: Any) -> None:
    suite = commands.add_parser(
        "qualification", help="run the formal-versus-empirical qualification suite"
    )
    suite.add_argument("--output", type=Path, help="new directory for the results")
    suite.add_argument("--json", dest="json_output", action="store_true")


def _qualification(args: Any, stdout: TextIO) -> int:
    import time

    from . import qualification

    started = time.perf_counter()
    results = qualification.run()
    elapsed = time.perf_counter() - started
    if args.output is not None:
        _write_evidence(
            args.output,
            {"catalog.json": qualification.export_catalog(), "results.json": results},
        )
    if args.json_output:
        stdout.write(canonical_json(results) + "\n")
        return 0
    for method, row in results["summary"].items():
        counts = ", ".join(f"{k} {v}" for k, v in row["counts"].items())
        stdout.write(f"{method}: detected {row['detected_of_bugs']} ({counts})\n")
    stdout.write(f"elapsed {elapsed:.1f} s on this machine (not retained)\n")
    return 0


def _add_distributed_parser(commands: Any) -> None:
    distributed = commands.add_parser(
        "check-distributed",
        help="model-check the prefill-to-decode KV transfer protocol",
    )
    distributed.add_argument("--variant", default="correct", help="correct or a mutant")
    distributed.add_argument("--requests", type=int, default=2)
    distributed.add_argument("--max-epoch", type=int, default=2)
    distributed.add_argument("--copies", type=int, default=2)
    distributed.add_argument("--max-states", type=int, default=2_000_000)
    distributed.add_argument("--output", type=Path, help="new directory for evidence")
    distributed.add_argument("--json", dest="json_output", action="store_true")


def _check_distributed(args: Any, stdout: TextIO) -> int:
    from . import distributed_model

    bounds = distributed_model.Bounds(
        args.requests, args.max_epoch, args.copies, args.max_states
    )
    report = distributed_model.check(args.variant, bounds)
    obligation, result = distributed_model.documents(report)
    if args.output is not None:
        _write_evidence(
            args.output,
            {
                "obligation.json": obligation,
                "result.json": result,
                "report.json": report,
            },
        )
    if args.json_output:
        stdout.write(canonical_json({"report": report, "result": result}) + "\n")
    else:
        stdout.write(
            f"{args.variant}: {result['status']} ({report['exploration']}, "
            f"{report['states']} states)\n"
        )
        if report["counterexample"]:
            stdout.write(
                "counterexample: " + " -> ".join(report["counterexample"]) + "\n"
            )
            stdout.write("violated: " + "; ".join(report["violations"]) + "\n")
    return {"PROVED": 0, "COUNTEREXAMPLE": 1}.get(result["status"], 3)


def _add_scheduler_parser(commands: Any) -> None:
    scheduler = commands.add_parser(
        "check-scheduler", help="model-check single-worker scheduling and lifecycle"
    )
    scheduler.add_argument("--variant", default="correct", help="correct or a mutant")
    scheduler.add_argument("--requests", type=int, default=3)
    scheduler.add_argument("--blocks", type=int, default=3)
    scheduler.add_argument("--batch", type=int, default=2)
    scheduler.add_argument("--length", type=int, default=2)
    scheduler.add_argument("--max-states", type=int, default=500_000)
    scheduler.add_argument("--output", type=Path, help="new directory for evidence")
    scheduler.add_argument("--json", dest="json_output", action="store_true")


def _check_scheduler(args: Any, stdout: TextIO) -> int:
    from . import scheduler_model

    bounds = scheduler_model.Bounds(
        args.requests, args.blocks, args.batch, args.length, args.max_states
    )
    report = scheduler_model.check(args.variant, bounds)
    obligation, result = scheduler_model.documents(report)
    if args.output is not None:
        _write_evidence(
            args.output,
            {
                "obligation.json": obligation,
                "result.json": result,
                "report.json": report,
            },
        )
    if args.json_output:
        stdout.write(canonical_json({"report": report, "result": result}) + "\n")
    else:
        stdout.write(
            f"{args.variant}: {result['status']} ({report['exploration']}, "
            f"{report['states']} states)\n"
        )
        if report["counterexample"]:
            stdout.write(
                "counterexample: " + " -> ".join(report["counterexample"]) + "\n"
            )
            stdout.write("violated: " + "; ".join(report["violations"]) + "\n")
    return {"PROVED": 0, "COUNTEREXAMPLE": 1}.get(result["status"], 3)


def _add_speculative_parser(commands: Any) -> None:
    speculative = commands.add_parser(
        "check-speculative",
        help="check speculative decoding target preservation (exact model)",
    )
    speculative.add_argument("--variant", default="correct", help="correct or a mutant")
    speculative.add_argument("--output", type=Path, help="new directory for evidence")
    speculative.add_argument("--json", dest="json_output", action="store_true")


def _check_speculative(args: Any, stdout: TextIO) -> int:
    from . import speculative

    if args.variant not in speculative.VARIANTS:
        raise ValueError(f"variant must be one of {', '.join(speculative.VARIANTS)}")
    report = speculative.check(args.variant)
    obligation, result = speculative.documents(report)
    evidence: dict[str, Any] = {
        "report.json": report,
        "obligation.json": obligation,
        "result.json": result,
    }
    if args.variant == "correct":
        evidence["finite_precision.json"] = speculative.finite_precision_report()
        evidence["two_token.json"] = {
            "correct": speculative.two_token_check(),
            "stale_draft": speculative.two_token_check(stale_draft=True),
        }
    if args.output is not None:
        _write_evidence(args.output, evidence)
    if args.json_output:
        stdout.write(canonical_json({"report": report, "result": result}) + "\n")
    else:
        stdout.write(
            f"{args.variant}: {result['status']} over {report['pairs_checked']} "
            f"distribution pairs; processors {report['processor_check']}\n"
        )
        if report["witness"]:
            stdout.write("witness: " + canonical_json(report["witness"]) + "\n")
    return {"PROVED": 0, "COUNTEREXAMPLE": 1}.get(result["status"], 3)


def _add_kernel_parsers(commands: Any) -> None:
    kernel = commands.add_parser(
        "check-kernel", help="check a kernel equivalence contract with a backend"
    )
    kernel.add_argument("--contract", type=Path, required=True)
    kernel.add_argument(
        "--backend", choices=("metria-reduction", "alive2"), required=True
    )
    kernel.add_argument(
        "--spec", type=Path, help="tiled reduction spec (metria-reduction)"
    )
    kernel.add_argument("--source", type=Path, help="reference LLVM IR (alive2)")
    kernel.add_argument("--target", type=Path, help="candidate LLVM IR (alive2)")
    kernel.add_argument("--alive-tv", help="alive-tv executable (default: on PATH)")
    kernel.add_argument("--timeout", type=float, default=60)
    kernel.add_argument(
        "--output", type=Path, help="new directory for retained evidence"
    )
    kernel.add_argument("--json", dest="json_output", action="store_true")
    example = commands.add_parser(
        "kernel-example", help="write the kernel qualification controls"
    )
    example.add_argument("--output", type=Path, required=True, help="new directory")


def _check_kernel(args: Any, stdout: TextIO) -> int:
    from . import kernels

    contract = kernels.validate_contract(_read(args.contract))
    if args.backend == "metria-reduction":
        if args.spec is None:
            raise ValueError("--spec is required for metria-reduction")
        record = kernels.check_reduction(contract, _read(args.spec))
    else:
        if args.source is None or args.target is None:
            raise ValueError("--source and --target are required for alive2")
        command = [args.alive_tv] if args.alive_tv else None
        record = kernels.run_alive2(
            args.source, args.target, command=command, timeout_s=args.timeout
        )
    obligation, result = kernels.documents(contract, record)
    if args.output is not None:
        _write_evidence(
            args.output,
            {
                "obligation.json": obligation,
                "result.json": result,
                "record.json": record,
            },
        )
    if args.json_output:
        stdout.write(canonical_json({"record": record, "result": result}) + "\n")
    else:
        stdout.write(f"{record['status']}: {record['reason']}\n")
        if "witness" in record:
            stdout.write("witness: " + canonical_json(record["witness"])[:300] + "\n")
    return {"PROVED": 0, "COUNTEREXAMPLE": 1}.get(record["status"], 3)


def _kernel_example(args: Any, stdout: TextIO) -> int:
    from . import kernels

    example = kernels.example()
    _write_evidence(args.output, {"example.json": example})
    for name, case in example["cases"].items():
        stdout.write(f"{name}: {case['record']['status']}\n")
    for label, row in example["qualification"].items():
        verdict = "qualified" if row["qualified"] else "rejected"
        stdout.write(f"{label}: {verdict}\n")
    return 0


def _add_kv_parsers(commands: Any) -> None:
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
    trace = commands.add_parser(
        "check-kv-trace", help="replay a recorded KV-cache trace against the model"
    )
    trace.add_argument("trace", type=Path, help="metria.kv_cache_trace.v1 document")
    trace.add_argument(
        "--output", type=Path, help="new directory for retained evidence"
    )
    trace.add_argument("--json", dest="json_output", action="store_true")
    record = commands.add_parser(
        "record-kv-trace", help="record a trace from the CPU reference allocator"
    )
    record.add_argument("--seed", type=int, default=0)
    record.add_argument("--steps", type=int, default=300)
    record.add_argument("--blocks", type=int, default=6)
    record.add_argument("--fault", default="none", help="none or an injected fault")
    record.add_argument(
        "--drop-every", type=int, default=0, help="drop every n-th event"
    )
    record.add_argument("--output", type=Path, required=True, help="new trace file")
    record.add_argument(
        "--overhead", action="store_true", help="also measure recording overhead"
    )


def _add_greedy_parsers(commands: Any) -> None:
    greedy = commands.add_parser(
        "check-greedy", help="certify next-token greedy stability for one context"
    )
    greedy.add_argument(
        "context", type=Path, help="JSON with contract, reference_logits and bound"
    )
    greedy.add_argument("--json", dest="json_output", action="store_true")
    example = commands.add_parser(
        "greedy-example", help="write the CPU worked example (FP8 weights, #284 bound)"
    )
    example.add_argument("--seed", type=int, default=6)
    example.add_argument("--output", type=Path, required=True, help="new directory")


def _check_greedy(args: Any, stdout: TextIO) -> int:
    from . import greedy

    document = _read(args.context)
    if not isinstance(document, dict) or not {
        "contract",
        "reference_logits",
        "bound",
    } <= set(document):
        raise ValueError("the context file needs contract, reference_logits and bound")
    certificate = greedy.decide(
        document["contract"], document["reference_logits"], document["bound"]
    )
    if args.json_output:
        stdout.write(canonical_json(certificate) + "\n")
    else:
        detail = certificate.get("reason") or f"margin {certificate.get('margin')}"
        stdout.write(
            f"{certificate['outcome']}: token {certificate.get('token')} ({detail})\n"
        )
    return {"stable": 0, "certified_change": 1}.get(certificate["outcome"], 3)


def _greedy_example(args: Any, stdout: TextIO) -> int:
    from . import greedy

    example = greedy.worked_example(args.seed)
    _write_evidence(
        args.output,
        {
            "example.json": example,
            "insufficiency.json": greedy.insufficiency_examples(),
        },
    )
    trajectory = example["trajectory"]
    stdout.write(
        f"seed {args.seed}: trajectory {trajectory['outcome']} "
        f"({trajectory['certified_prefix']} tokens); coverage "
        f"{example['coverage']['certified_stable_fraction']} certified stable\n"
    )
    return 0


def _add_numeric_parser(commands: Any) -> None:
    numeric = commands.add_parser(
        "check-numeric", help="certify the FP8 E4M3 quantization error bound"
    )
    numeric.add_argument("--variant", default="correct", help="correct or a mutant")
    numeric.add_argument(
        "--exhaustive", action="store_true", help="also check every float16 input"
    )
    numeric.add_argument("--native", action="store_true", help="compare with PyTorch")
    numeric.add_argument(
        "--output", type=Path, help="new directory for retained evidence"
    )
    numeric.add_argument("--json", dest="json_output", action="store_true")


def _add_counterexample_parsers(commands: Any) -> None:
    witness = commands.add_parser(
        "witness", help="write a replayable counterexample witness (reviewed export)"
    )
    source = witness.add_mutually_exclusive_group(required=True)
    source.add_argument("--from-model", metavar="VARIANT", help="faulty model variant")
    source.add_argument("--from-trace", type=Path, help="trace whose check fails")
    witness.add_argument(
        "--operations", help="explicit model actions separated by ';' (--from-model)"
    )
    witness.add_argument("--minimize", action="store_true")
    witness.add_argument(
        "--preserve-runtime",
        metavar="FAULT",
        help="while minimizing, keep reproduction on this reference build",
    )
    witness.add_argument("--budget", type=int, default=2000, help="minimization checks")
    witness.add_argument("--output", type=Path, required=True, help="new witness file")
    witness.add_argument(
        "--reviewed",
        action="store_true",
        help="confirm the redacted witness was reviewed before export",
    )
    replay = commands.add_parser(
        "replay", help="replay a counterexample witness in a harness (no commands run)"
    )
    replay.add_argument("witness", type=Path)
    replay.add_argument("--harness", choices=("model", "reference"), default="model")
    replay.add_argument("--fault", default="none", help="reference build under test")
    replay.add_argument(
        "--obligation", type=Path, help="obligation the witness must target"
    )
    replay.add_argument("--expect", help="expected outcome; exit 0 only on a match")
    replay.add_argument("--output", type=Path, help="new replay report file")
    replay.add_argument("--json", dest="json_output", action="store_true")


def _witness(args: Any, stdout: TextIO) -> int:
    from . import counterexample as cx

    if not args.reviewed:
        raise ValueError(
            "witnesses may hold private trace structure: review it, then pass --reviewed"
        )
    if args.output.exists():
        raise FileExistsError("output already exists; choose a new file")
    if args.from_trace is not None:
        witness = cx.from_trace(_read(args.from_trace))
    elif args.operations:
        steps = [op.strip() for op in args.operations.split(";") if op.strip()]
        witness = cx.from_model_operations(args.from_model, steps)
    else:
        from . import kv_model

        report = kv_model.check(args.from_model)
        witness = cx.from_model_report(report, *kv_model.documents(report))
    if args.minimize:
        witness, stats = cx.minimize(witness, args.budget, args.preserve_runtime)
        stdout.write(
            f"minimized {stats['before']} -> {stats['after']} operations "
            f"in {stats['checks']} checks"
            + (" (budget exhausted)" if stats["budget_exhausted"] else "")
            + "\n"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes((canonical_json(witness) + "\n").encode())
    stdout.write(
        f"{witness['regression_id']} ({witness['violated']}, "
        f"{len(witness['operations'])} operations) -> {args.output}\n"
    )
    return 0


def _replay(args: Any, stdout: TextIO) -> int:
    from . import counterexample as cx

    if args.expect is not None and args.expect not in cx.OUTCOMES:
        raise ValueError(f"--expect must be one of {', '.join(cx.OUTCOMES)}")
    obligation = None if args.obligation is None else _read(args.obligation)
    report = cx.replay(_read(args.witness), args.harness, args.fault, obligation)
    if args.output is not None:
        if args.output.exists():
            raise FileExistsError("output already exists; choose a new file")
        args.output.write_bytes((canonical_json(report) + "\n").encode())
    if args.json_output:
        stdout.write(canonical_json(report) + "\n")
    else:
        stdout.write(
            f"{report['regression_id']} [{args.harness}]: {report['outcome']} "
            f"({report['reason']})\n"
        )
        for violation in report["violations"]:
            stdout.write(f"violated: {violation}\n")
    if args.expect is not None:
        return 0 if report["outcome"] == args.expect else 1
    if report["outcome"].startswith("reproduced"):
        return 0
    return 1 if report["outcome"] == "not_reproduced" else 3


def _check_numeric(args: Any, stdout: TextIO) -> int:
    from . import numeric

    if args.variant not in numeric.VARIANTS:
        raise ValueError(f"variant must be one of {', '.join(numeric.VARIANTS)}")
    cert = numeric.certificate()
    obligation, result = numeric.documents(cert, args.variant)
    evidence: dict[str, Any] = {
        "certificate.json": cert,
        "obligation.json": obligation,
        "result.json": result,
    }
    found = numeric.witness(args.variant)
    if found is not None:
        evidence["witness.json"] = found
    if args.exhaustive:
        evidence["exhaustive.json"] = numeric.exhaustive(args.variant)
    if args.native:
        evidence["native.json"] = numeric.native_comparison()
    if args.output is not None:
        _write_evidence(args.output, evidence)
    if args.json_output:
        named = {name.removesuffix(".json"): value for name, value in evidence.items()}
        stdout.write(canonical_json(named) + "\n")
        return {"PROVED": 0, "COUNTEREXAMPLE": 1}.get(result["status"], 3)
    stdout.write(
        f"{args.variant}: {result['status']} ({result['strength']}, {result['trust']}); "
        f"|error| <= max(|x| * {cert['bound']['relative']}, "
        f"s * {cert['bound']['absolute']})\n"
    )
    if found is not None:
        stdout.write("witness: " + canonical_json(found) + "\n")
    if args.exhaustive:
        row = evidence["exhaustive.json"]
        stdout.write(
            f"float16: {row['in_domain']} in domain, max error/bound "
            f"{row['max_error_over_bound']}, {len(row['violations'])} violations\n"
        )
    if args.native:
        stdout.write(f"native: {evidence['native.json']['status']}\n")
    return {"PROVED": 0, "COUNTEREXAMPLE": 1}.get(result["status"], 3)


def _write_evidence(output: Path, documents: dict[str, Any]) -> None:
    if output.exists():
        raise FileExistsError("output already exists; choose a new directory")
    output.mkdir(parents=True)
    for name, value in documents.items():
        (output / name).write_bytes((canonical_json(value) + "\n").encode())


def _check_trace(args: Any, stdout: TextIO) -> int:
    from . import kv_trace

    report = kv_trace.check_trace(_read(args.trace))
    obligation, result = kv_trace.documents(report)
    if args.output is not None:
        _write_evidence(
            args.output,
            {
                "obligation.json": obligation,
                "result.json": result,
                "report.json": report,
            },
        )
    if args.json_output:
        stdout.write(canonical_json({"report": report, "result": result}) + "\n")
    else:
        stdout.write(
            f"{report['status']}: {result['status']} ({report['replayed']} of "
            f"{report['events']} events replayed, profile {report['profile_status']})\n"
        )
        for reason in report["completeness"]["reasons"]:
            stdout.write(f"incomplete: {reason}\n")
        for violation in report["violations"]:
            stdout.write(f"violated: {violation}\n")
    return {"BOUNDED_PASS": 0, "COUNTEREXAMPLE": 1}.get(result["status"], 3)


def _record_trace(args: Any, stdout: TextIO) -> int:
    from . import kv_reference

    if args.output.exists():
        raise FileExistsError("output already exists; choose a new file")
    trace = kv_reference.run_workload(
        args.seed, args.steps, args.blocks, args.fault, args.drop_every
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes((canonical_json(trace) + "\n").encode())
    stdout.write(f"recorded {len(trace['events'])} events to {args.output}\n")
    if args.overhead:
        cost = kv_reference.measure_overhead(args.seed, args.steps)
        stdout.write(
            f"overhead: {cost['ns_per_event']:.0f} ns/event "
            f"(x{cost['overhead_ratio']:.2f} of the unrecorded run)\n"
        )
    return 0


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
        _write_evidence(
            args.output,
            {
                "obligation.json": obligation,
                "result.json": result,
                "report.json": report,
            },
        )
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


_HANDLERS: dict[str, Any] = {
    "requirements": _requirements,
    "qualification": _qualification,
    "check-distributed": _check_distributed,
    "check-scheduler": _check_scheduler,
    "check-speculative": _check_speculative,
    "check-kernel": _check_kernel,
    "kernel-example": _kernel_example,
    "check-kv-cache": _check_kv,
    "check-gate": _check_gate,
    "plan": _plan,
    "check-greedy": _check_greedy,
    "greedy-example": _greedy_example,
    "check-numeric": _check_numeric,
    "witness": _witness,
    "replay": _replay,
    "check-kv-trace": _check_trace,
    "record-kv-trace": _record_trace,
    "inspect": _inspect,
    "verify": _verify,
}


def formal_command(args: Any, stdout: TextIO) -> int:
    handler = _HANDLERS.get(args.formal_command)
    if handler is not None:
        return int(handler(args, stdout))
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
