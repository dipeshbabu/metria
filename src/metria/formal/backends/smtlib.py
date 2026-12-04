"""SMT-LIB2 backend over a pinned external solver binary (staged).

The query asserts the **negation** of the property: UNSAT means no
counterexample exists in the encoded domain, SAT means the solver found one
(its model is retained as the countermodel). Assumptions are checked
separately: an UNSAT assumption query means the obligation would hold
vacuously, so the witness is ``unsatisfiable``.

Safety and reproducibility:

* Only a documented subset of SMT-LIB2 commands is accepted (no ``include``,
  output channels or other side effects), with exactly one ``check-sat``.
* Solvers run through Metria's bounded subprocess runner: no shell, closed
  stdin, a deadline with process-tree cleanup, capped output and a minimal
  environment. Memory is limited through the solver's own option where it has
  one; network access is not isolated, which is documented, not assumed.
* The solver version must equal the pinned version. A missing binary, version
  mismatch, timeout, ``unknown``, nonzero exit and unparseable output each map
  to a labelled outcome. Solver verdicts are ``trusted_solver`` evidence:
  without an independent proof checker they are never certificates.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...processes import run_process
from ..contracts import RESULT_SCHEMA, canonical_json, obligation_digest

EXECUTION_SCHEMA = "metria.formal_execution.v1"
MAX_QUERY_BYTES = 1_000_000
MAX_OUTPUT_BYTES = 4 * 1024 * 1024
ALLOWED_COMMANDS = frozenset(
    {
        "set-logic",
        "set-info",
        "set-option",
        "declare-const",
        "declare-fun",
        "declare-sort",
        "define-fun",
        "define-sort",
        "assert",
        "check-sat",
        "get-model",
        "exit",
    }
)
ALLOWED_OPTIONS = frozenset({":produce-models", ":random-seed"})


class QueryError(ValueError):
    """The SMT-LIB2 query is outside the supported subset."""


@dataclass(frozen=True)
class SolverProfile:
    name: str
    version_args: tuple[str, ...]
    version_pattern: re.Pattern[str]

    def arguments(
        self, query: Path, timeout_s: int, memory_mb: int | None
    ) -> list[str]:
        if self.name == "z3":
            args = ["-smt2", f"-T:{timeout_s}"]
            if memory_mb is not None:
                args.append(f"-memory:{memory_mb}")
            return [*args, str(query)]
        return ["--lang=smt2", f"--tlimit={timeout_s * 1000}", str(query)]


PROFILES = {
    "z3": SolverProfile("z3", ("--version",), re.compile(r"Z3 version (\S+)")),
    "cvc5": SolverProfile("cvc5", ("--version",), re.compile(r"cvc5 version (\S+)")),
}


def _tokens(text: str) -> list[str]:
    """Tokenize SMT-LIB2: parentheses, strings, quoted symbols, atoms."""

    tokens: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char.isspace():
            index += 1
        elif char == ";":
            end = text.find("\n", index)
            index = len(text) if end < 0 else end + 1
        elif char in "()":
            tokens.append(char)
            index += 1
        elif char in '"|':
            end = text.find(char, index + 1)
            while char == '"' and end >= 0 and text.startswith('""', end):
                end = text.find(char, end + 2)
            if end < 0:
                raise QueryError("unterminated string or quoted symbol")
            tokens.append(text[index : end + 1])
            index = end + 1
        else:
            end = index
            while (
                end < len(text) and not text[end].isspace() and text[end] not in '();"|'
            ):
                end += 1
            tokens.append(text[index:end])
            index = end
    return tokens


def validate_query(text: str) -> list[str]:
    """Return the top-level command names, or raise ``QueryError``."""

    if len(text.encode("utf-8")) > MAX_QUERY_BYTES:
        raise QueryError("query exceeds the size bound")
    tokens = _tokens(text)
    commands: list[str] = []
    depth = 0
    for position, token in enumerate(tokens):
        if token == "(":
            if depth == 0:
                head = tokens[position + 1] if position + 1 < len(tokens) else ""
                if head not in ALLOWED_COMMANDS:
                    raise QueryError(f"command {head!r} is not in the supported subset")
                if head == "set-option":
                    option = tokens[position + 2] if position + 2 < len(tokens) else ""
                    if option not in ALLOWED_OPTIONS:
                        raise QueryError(f"option {option!r} is not allowed")
                commands.append(head)
            depth += 1
        elif token == ")":
            depth -= 1
            if depth < 0:
                raise QueryError("unbalanced parentheses")
        elif depth == 0:
            raise QueryError("text outside a command")
    if depth:
        raise QueryError("unbalanced parentheses")
    if commands.count("check-sat") != 1:
        raise QueryError("the query must contain exactly one check-sat")
    if "get-model" in commands and commands.index("get-model") < commands.index(
        "check-sat"
    ):
        raise QueryError("get-model must follow check-sat")
    return commands


def _environment() -> dict[str, str]:
    keep = ("PATH", "SYSTEMROOT", "TEMP", "TMP")
    return {key: os.environ[key] for key in keep if key in os.environ}


def solver_version(command: Sequence[str], profile: SolverProfile) -> str | None:
    try:
        result = run_process(
            [*command, *profile.version_args],
            timeout_s=20,
            env=_environment(),
            max_output_bytes=4096,
        )
    except (OSError, ValueError, RuntimeError):
        return None
    match = profile.version_pattern.search(result.stdout + result.stderr)
    return match.group(1) if match and result.returncode == 0 else None


def inspect(solvers: Mapping[str, str | None] | None = None) -> list[dict[str, Any]]:
    """Discover each profile's executable and version; never raises."""

    rows = []
    for name, profile in PROFILES.items():
        path = (solvers or {}).get(name) or shutil.which(name)
        version = solver_version([path], profile) if path else None
        rows.append(
            {
                "backend": "smtlib",
                "profile": name,
                "available": version is not None,
                "version": version,
                "status": "available"
                if version
                else ("unreadable" if path else "missing"),
                "independent_checker": False,
            }
        )
    return rows


def _outcome(stdout: str, returncode: int, timed_out: bool) -> tuple[str, str]:
    """(outcome, reason) from solver output; outcome is sat/unsat/unknown/error."""

    if timed_out:
        return "unknown", "timeout"
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    first = lines[0] if lines else ""
    if first in ("sat", "unsat"):
        return first, "solver"
    if first in ("unknown", "timeout"):
        return "unknown", "timeout" if first == "timeout" else "solver_unknown"
    if first.startswith("(error"):
        return "error", "solver_error"
    if returncode != 0:
        return "error", f"exit_{returncode}"
    return "error", "invalid_output"


def _digest(data: str | bytes) -> str:
    return hashlib.sha256(
        data.encode("utf-8") if isinstance(data, str) else data
    ).hexdigest()


def _run(
    command: Sequence[str],
    profile: SolverProfile,
    query: Path,
    timeout_s: int,
    memory_mb: int | None,
) -> dict[str, Any]:
    result = run_process(
        [*command, *profile.arguments(query, timeout_s, memory_mb)],
        # A little grace beyond the solver's own limit before Metria kills it.
        timeout_s=timeout_s + 5,
        env=_environment(),
        max_output_bytes=MAX_OUTPUT_BYTES,
    )
    outcome, reason = _outcome(result.stdout, result.returncode, result.timed_out)
    if result.stdout_truncated and outcome != "unknown":
        outcome, reason = "error", "output_exceeded"
    return {
        "outcome": outcome,
        "reason": reason,
        "exit_code": result.returncode,
        "timed_out": result.timed_out,
        "elapsed_s": round(result.elapsed_s, 3),
        "command_fingerprint": result.command_fingerprint,
        "stdout": result.stdout,
        "stdout_sha256": _digest(result.stdout),
    }


_DOMAIN_STATUS = {
    "bounded": ("BOUNDED_PASS", "bounded"),
    "enumerated": ("PROVED", "exhaustive"),
    "finite_state": ("PROVED", "exhaustive"),
    "unbounded": ("PROVED", "theorem"),
}


def _status(outcome: str, reason: str, domain: Mapping[str, Any]) -> tuple[str, str]:
    if outcome == "unsat":
        return _DOMAIN_STATUS[domain["kind"]]
    if outcome == "sat":
        return "COUNTEREXAMPLE", "none"
    if outcome == "unknown":
        return "UNKNOWN", "none"
    if reason in ("missing", "version_mismatch"):
        return "UNSUPPORTED", "none"
    return "ERROR", "none"


def _witness(run: Mapping[str, Any] | None, query_sha: str | None) -> dict[str, str]:
    if run is None:
        return {"status": "unknown"}
    if run["outcome"] == "sat":
        return {
            "status": "satisfiable",
            "digest": _digest(f"{query_sha}:{run['stdout_sha256']}"),
        }
    if run["outcome"] == "unsat":
        return {"status": "unsatisfiable"}
    return {"status": "unknown"}


def _result(
    obligation: Mapping[str, Any],
    profile: str,
    version: str | None,
    record: Mapping[str, Any],
    run: Mapping[str, Any],
    witness_run: Mapping[str, Any] | None,
    witness_override: Mapping[str, str] | None,
) -> dict[str, Any]:
    status, strength = _status(run["outcome"], run["reason"], obligation["domain"])
    limits = record["limits"]
    result: dict[str, Any] = {
        "schema": RESULT_SCHEMA,
        "obligation_id": obligation["obligation_id"],
        "obligation_sha256": obligation_digest(obligation),
        "status": status,
        "strength": strength,
        "scope": obligation["subject"]["scope"],
        "backend": {"name": f"smtlib/{profile}", "version": version or "unavailable"},
        "trust": "trusted_solver",
        "evidence_sha256": _digest(canonical_json(record)),
        "assumption_witness": dict(witness_override)
        if witness_override
        else _witness(witness_run, record["assumptions_sha256"]),
        "limits": {
            "time_s": limits["time_s"],
            **({"memory_mb": limits["memory_mb"]} if limits["memory_mb"] else {}),
        },
    }
    if strength == "bounded":
        result["bound"] = obligation["domain"]["bound"]
    if status == "COUNTEREXAMPLE":
        result["counterexample_sha256"] = _digest(run.get("stdout", ""))
    return result


def verify(
    obligation: Mapping[str, Any],
    query_text: str,
    *,
    profile: str,
    command: Sequence[str],
    pinned_version: str,
    workdir: Path,
    assumptions_text: str | None = None,
    timeout_s: int = 60,
    memory_mb: int | None = None,
    justification: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one obligation; return (formal result, execution record).

    Query files are written into ``workdir`` (which must exist) so the exact
    bytes the solver saw are retained beside the evidence.
    """

    if profile not in PROFILES:
        raise QueryError(f"unknown solver profile {profile!r}")
    if not 1 <= timeout_s <= 86_400:
        raise QueryError("timeout must be 1-86400 seconds")
    if memory_mb is not None and not 64 <= memory_mb <= 1_048_576:
        raise QueryError("memory must be 64-1048576 MB")
    validate_query(query_text)
    if assumptions_text is not None:
        validate_query(assumptions_text)
    solver = PROFILES[profile]
    record: dict[str, Any] = {
        "schema": EXECUTION_SCHEMA,
        "backend": "smtlib",
        "profile": profile,
        "pinned_version": pinned_version,
        "query_sha256": _digest(query_text),
        "assumptions_sha256": None
        if assumptions_text is None
        else _digest(assumptions_text),
        "limits": {
            "time_s": timeout_s,
            "memory_mb": memory_mb,
            "memory_enforced": profile == "z3" and memory_mb is not None,
            "network_isolated": False,
        },
        "platform": sys.platform,
    }
    version = solver_version(command, solver)
    query_path = workdir / "query.smt2"
    query_path.write_bytes(query_text.encode("utf-8"))
    run: dict[str, Any]
    if version is None:
        run = {"outcome": "error", "reason": "missing"}
    elif version != pinned_version:
        run = {
            "outcome": "error",
            "reason": "version_mismatch",
            "found_version": version,
        }
    else:
        run = _run(command, solver, query_path, timeout_s, memory_mb)
    witness_run = None
    if version == pinned_version and assumptions_text is not None:
        assumption_path = workdir / "assumptions.smt2"
        assumption_path.write_bytes(assumptions_text.encode("utf-8"))
        witness_run = _run(command, solver, assumption_path, timeout_s, memory_mb)
    witness_override = (
        {"status": "justified", "justification": justification}
        if assumptions_text is None and justification
        else None
    )
    record["solver_version"] = version
    record["query"] = {k: v for k, v in run.items() if k != "stdout"}
    record["assumptions"] = (
        None
        if witness_run is None
        else {k: v for k, v in witness_run.items() if k != "stdout"}
    )
    result = _result(
        obligation, profile, version, record, run, witness_run, witness_override
    )
    # Retain exact bytes so each file hashes to the digest recorded for it
    # (solver output may use CRLF; text mode would translate it).
    if "counterexample_sha256" in result:
        (workdir / "countermodel.txt").write_bytes(
            run.get("stdout", "").encode("utf-8")
        )
    if "stdout" in run:
        (workdir / "solver-output.txt").write_bytes(run["stdout"].encode("utf-8"))
    return result, record
