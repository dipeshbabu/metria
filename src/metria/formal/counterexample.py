"""Replayable counterexamples for the KV-cache formal checks (#283, staged).

A ``metria.formal_counterexample.v1`` witness records:

- the obligation and subject it violates;
- the origin (the #281 model check or a #282 runtime trace);
- the bounds and the empty initial state;
- the operations, the violated invariant and a stable regression ID.

KV witnesses carry no symbolic values: every operation is concrete. The
witness digest covers everything, so any edit is detected as tampering.

Witnesses are **declarative**. Replay interprets the operations in a harness
and never executes commands from the witness. Harnesses:

* ``model``: the operations run through the model's transition relation
  (#281) or, for trace witnesses, the trace checker (#282);
* ``reference``: the operations are mapped onto Metria's pinned CPU
  reference allocator (profile ``metria-reference-v1``). Its recorded trace
  is then checked. This is the only runtime with a qualified mapping.

Outcomes keep model and runtime evidence apart:

| Outcome | Meaning |
|---|---|
| ``reproduced_in_model`` | The model harness reaches the same violation |
| ``reproduced_in_runtime`` | The runtime's own trace shows a violation |
| ``not_reproduced`` | Every operation ran and no violation followed, or the runtime refused the unsafe operation |
| ``inconclusive`` | The runtime could not follow the witness, so nothing is claimed |
| ``unsupported`` | No qualified mapping exists |

Trace witnesses are redacted before they are written. Namespaces and prefix
keys, which may encode prompt content, are replaced by pseudonyms that
preserve equality, and identifiers are normalized. Exporting a witness still
requires an explicit review acknowledgement.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from typing import Any

from . import kv_model as km
from . import kv_reference as kr
from . import kv_trace as kt
from .contracts import canonical_json

SCHEMA = "metria.formal_counterexample.v1"
REPLAY_SCHEMA = "metria.formal_replay.v1"
VERSION = "1"
MAX_OPERATIONS = 10_000
HARNESSES = ("model", "reference")
OUTCOMES = (
    "reproduced_in_model",
    "reproduced_in_runtime",
    "not_reproduced",
    "inconclusive",
    "unsupported",
)
# The reference allocator's fault that implements each faulty model variant.
FAULT_FOR_VARIANT = {
    "correct": "none",
    "broken_refcount": "skip_ref_increment",
    "premature_eviction": "evict_referenced",
    "stale_reuse": "release_during_read",
    "incompatible_prefix": "ignore_namespace",
}
_FIELDS = {
    "schema",
    "regression_id",
    "witness_sha256",
    "origin",
    "obligation_id",
    "obligation_sha256",
    "subject",
    "property_id",
    "model_version",
    "initial_state",
    "bounds",
    "operations",
    "violated",
    "symbolic_values",
}


# Model checkers whose witnesses replay through their own ``replay`` function:
# kind -> (module, report schema, bound fields, regression-ID prefix).
_REGISTERED = {
    "scheduler_model": (
        "scheduler_model",
        "metria.scheduler_model_check.v1",
        ("requests", "blocks", "batch", "length"),
        "sched-",
    ),
    "distributed_model": (
        "distributed_model",
        "metria.distributed_model_check.v1",
        ("requests", "max_epoch", "copies"),
        "dist-",
    ),
}
_KINDS = ("kv_model", "kv_trace", *_REGISTERED)


_KV_BOUNDS = ("requests", "blocks", "max_generation")


class CounterexampleError(ValueError):
    """A witness is malformed, tampered with, too large or mismatched."""


def _digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _seal(witness: dict[str, Any]) -> dict[str, Any]:
    core = {
        "origin": witness["origin"],
        "operations": witness["operations"],
        "violated": witness["violated"],
        "bounds": witness["bounds"],
    }
    registered = _REGISTERED.get(witness["origin"].get("kind", ""))
    prefix = registered[3] if registered else "kv-"
    witness["regression_id"] = prefix + _digest(core)[:16]
    witness.pop("witness_sha256", None)
    witness["witness_sha256"] = _digest(witness)
    return witness


def _name(violation: str) -> str:
    return violation.split(":", 1)[0]


def from_model_report(
    report: dict[str, Any], obligation: dict[str, Any], result: dict[str, Any]
) -> dict[str, Any]:
    """A witness from a violated model-check report (#281 or #288) and its documents."""

    if report.get("status") != "violated" or not report.get("counterexample"):
        raise CounterexampleError("the model check found no counterexample")
    _bound(obligation, result)
    kind = next(
        (name for name, row in _REGISTERED.items() if row[1] == report.get("schema")),
        "kv_model",
    )
    keys = _REGISTERED[kind][2] if kind in _REGISTERED else _KV_BOUNDS
    return _seal(
        {
            "schema": SCHEMA,
            "origin": {
                "kind": kind,
                "backend": result["backend"],
                "variant": report["variant"],
            },
            **_identity(obligation),
            "model_version": report["model_version"],
            "initial_state": "empty",
            "bounds": {k: report["bounds"][k] for k in keys},
            "operations": list(report["counterexample"][1:]),
            "violated": _name(report["violations"][0]),
            "symbolic_values": {},
        }
    )


def from_model_operations(variant: str, operations: Sequence[str]) -> dict[str, Any]:
    """A witness from explicit model actions; they must reach a violation."""

    report = km.check(variant)
    obligation, result = km.documents(report)
    if report["status"] != "violated":
        raise CounterexampleError(
            f"the {variant} model has no counterexample to witness"
        )
    witness = from_model_report(report, obligation, result)
    witness = {k: v for k, v in witness.items() if k != "witness_sha256"}
    witness["operations"] = list(operations)
    if not witness["operations"] or len(witness["operations"]) > MAX_OPERATIONS:
        raise CounterexampleError(f"give 1-{MAX_OPERATIONS} operations")
    found = _replay_model(witness)["violations"]
    if not found:
        raise CounterexampleError(f"the operations do not violate the {variant} model")
    witness["violated"] = _name(found[0])
    return _seal(witness)


def _bound(obligation: dict[str, Any], result: dict[str, Any]) -> None:
    from .contracts import obligation_digest

    if result.get("status") != "COUNTEREXAMPLE" or result.get(
        "obligation_sha256"
    ) != obligation_digest(obligation):
        raise CounterexampleError(
            "the result is not a counterexample for this obligation"
        )


def _identity(obligation: dict[str, Any]) -> dict[str, Any]:
    from .contracts import obligation_digest

    return {
        "obligation_id": obligation["obligation_id"],
        "obligation_sha256": obligation_digest(obligation),
        "subject": obligation["subject"],
        "property_id": obligation["property_id"],
    }


def redact(events: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Equality-preserving pseudonyms for namespaces, prefixes and identifiers."""

    names: dict[tuple[str, str], str] = {}

    def alias(kind: str, value: Any) -> str:
        key = (kind, str(value))
        if key not in names:
            names[key] = f"{kind}{sum(1 for k in names if k[0] == kind)}"
        return names[key]

    kinds = {"request": "r", "block": "b", "namespace": "ns", "prefix": "p"}
    redacted = []
    for seq, event in enumerate(events):
        row: dict[str, Any] = {"seq": seq, "op": event["op"]}
        for name, kind in kinds.items():
            if name in event:
                row[name] = alias(kind, event[name])
        for name in ("refcount", "generation"):
            if name in event:
                row[name] = event[name]
        redacted.append(row)
    return redacted


def from_trace(trace: dict[str, Any]) -> dict[str, Any]:
    """A redacted witness from a trace whose check is a counterexample."""

    report = kt.check_trace(trace)
    if report["status"] != "counterexample":
        raise CounterexampleError(
            f"the trace check is {report['status']}, not a counterexample"
        )
    obligation, result = kt.documents(report)
    events = kt.validate_trace(trace)["events"][: report["replayed"]]
    return _seal(
        {
            "schema": SCHEMA,
            "origin": {
                "kind": "kv_trace",
                "backend": result["backend"],
                "profile": report["runtime"]["profile"],
            },
            **_identity(obligation),
            "model_version": report["model_version"],
            "initial_state": "empty",
            "bounds": {"events": len(events)},
            "operations": redact(events),
            "violated": _name(report["violations"][0]),
            "symbolic_values": {},
        }
    )


def validate_witness(
    value: Any, obligation: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Check shape, size, digests and (optionally) the obligation it targets."""

    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise CounterexampleError(f"witness schema must be {SCHEMA}")
    if set(value) != _FIELDS:
        raise CounterexampleError("witness fields are missing or unknown")
    operations = value["operations"]
    if not isinstance(operations, list) or not operations:
        raise CounterexampleError("witness operations must be a non-empty list")
    if len(operations) > MAX_OPERATIONS:
        raise CounterexampleError(
            f"witness exceeds the {MAX_OPERATIONS}-operation limit"
        )
    kind = value["origin"].get("kind") if isinstance(value["origin"], dict) else None
    if kind not in _KINDS or value["initial_state"] != "empty":
        raise CounterexampleError("unknown witness origin or initial state")
    if value["symbolic_values"] != {}:
        raise CounterexampleError("KV witnesses carry no symbolic values")
    resealed = _seal({k: v for k, v in value.items() if k != "witness_sha256"})
    if resealed != value:
        raise CounterexampleError(
            "witness digest or regression ID does not match: tampered"
        )
    if obligation is not None:
        from .contracts import obligation_digest

        if (
            obligation_digest(obligation) != value["obligation_sha256"]
            or obligation["subject"] != value["subject"]
        ):
            raise CounterexampleError(
                "witness is for a different obligation or subject"
            )
    return value


# --- operations as events -----------------------------------------------------


def _model_bounds(witness: dict[str, Any]) -> km.Bounds:
    bounds = witness["bounds"]
    try:
        limits = km.Bounds(
            bounds["requests"], bounds["blocks"], bounds["max_generation"]
        )
        limits.validate()
    except (KeyError, TypeError, ValueError) as error:
        raise CounterexampleError(f"witness bounds are invalid: {error}") from None
    return limits


def model_events(witness: dict[str, Any]) -> list[dict[str, Any]] | str:
    """Model actions as runtime events, or the reason they do not replay."""

    variant = witness["origin"]["variant"]
    bounds = _model_bounds(witness)
    state, events = km.initial(bounds), []
    for index, label in enumerate(witness["operations"]):
        following = dict(km.successors(state, variant, bounds)).get(label)
        if following is None:
            return f"operation {index} ({label}) is not enabled in the {variant} model"
        events.append(_as_event(label, state))
        state = following
    return events


def _as_event(label: str, state: km.State) -> dict[str, Any]:
    op, _, raw = label.rstrip(")").partition("(")
    args = dict(
        (part[0] if part[0] in "rb" else part[:2], part) for part in raw.split(",")
    )
    event: dict[str, Any] = {"op": op}
    if "r" in args:
        event["request"] = args["r"]
    if "b" in args:
        event["block"] = args["b"]
    if op == "start":
        event["namespace"] = args["ns"]
    if op in ("append", "hit"):
        request = state[1][int(args["r"][1:])]
        position = len(request.held) - (1 if op == "append" else 0)
        event["prefix"] = "/".join(km.SEQUENCES[request.sequence][: position + 1])
    return event


def _with_seq(events: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**e, "seq": i} for i, e in enumerate(events)]


def _trace(events: Sequence[dict[str, Any]], profile: str, tool: str) -> dict[str, Any]:
    return {
        "schema": kt.TRACE_SCHEMA,
        "runtime": {
            "engine": "metria-replay",
            "version": VERSION,
            "profile": profile,
            "instrumentation": tool,
        },
        "capture": {"complete": True, "dropped_events": 0},
        "events": _with_seq(events),
    }


# --- harnesses ------------------------------------------------------------------


def _outcome(outcome: str, reason: str, **extra: Any) -> dict[str, Any]:
    return {"outcome": outcome, "reason": reason, "violations": [], **extra}


def _replay_registered(witness: dict[str, Any]) -> dict[str, Any]:
    import importlib

    kind = witness["origin"]["kind"]
    module_name, _, fields, _ = _REGISTERED[kind]
    model = importlib.import_module(f"{__package__}.{module_name}")
    variant = witness["origin"]["variant"]
    try:
        bounds = model.Bounds(**{k: witness["bounds"][k] for k in fields})
        bounds.validate()
    except (KeyError, TypeError, ValueError) as error:
        raise CounterexampleError(f"witness bounds are invalid: {error}") from None
    stopped, found = model.replay(variant, bounds, list(witness["operations"]))
    if stopped is not None:
        return _outcome("not_reproduced", stopped)
    if any(_name(v) == witness["violated"] for v in found):
        return _outcome(
            "reproduced_in_model",
            f"the {variant} {kind.replace('_', ' ')} reaches the violation",
            violations=found,
        )
    return _outcome(
        "not_reproduced", "the final state violates nothing", violations=found
    )


def _replay_model(witness: dict[str, Any]) -> dict[str, Any]:
    if witness["origin"]["kind"] in _REGISTERED:
        return _replay_registered(witness)
    if witness["origin"]["kind"] == "kv_trace":
        report = kt.check_trace(
            _trace(witness["operations"], witness["origin"]["profile"], "witness")
        )
        found = report["violations"]
        if (
            report["status"] == "counterexample"
            and _name(found[0]) == witness["violated"]
        ):
            return _outcome(
                "reproduced_in_model",
                "the trace checker reaches the violation",
                violations=found,
            )
        return _outcome(
            "not_reproduced", f"the trace check is {report['status']}", violations=found
        )
    variant = witness["origin"]["variant"]
    bounds = _model_bounds(witness)
    state = km.initial(bounds)
    for index, label in enumerate(witness["operations"]):
        following = dict(km.successors(state, variant, bounds)).get(label)
        if following is None:
            return _outcome(
                "not_reproduced", f"operation {index} ({label}) is not enabled"
            )
        state = following
    found = km.violations(state, variant)
    if any(_name(v) == witness["violated"] for v in found):
        return _outcome(
            "reproduced_in_model",
            f"the {variant} model reaches the violation",
            violations=found,
        )
    return _outcome(
        "not_reproduced", "the final state violates nothing", violations=found
    )


class _Diverged(Exception):
    pass


class _Refused(Exception):
    pass


def _run_reference(
    events: Sequence[dict[str, Any]], blocks: int, fault: str
) -> tuple[kr.Recorder, ReferenceSteps]:
    recorder = kr.Recorder()
    steps = ReferenceSteps(kr.ReferenceCache(blocks, fault, recorder), recorder)
    for index, event in enumerate(events):
        nxt = events[index + 1] if index + 1 < len(events) else None
        steps.apply(event, nxt)
    return recorder, steps


class ReferenceSteps:
    """Map witness events onto the reference allocator, refusing to guess."""

    def __init__(self, cache: kr.ReferenceCache, recorder: kr.Recorder) -> None:
        self.cache, self.recorder = cache, recorder
        self.blocks: dict[str, str] = {}

    def _bind(self, witness_block: str, runtime_block: str) -> None:
        if self.blocks.setdefault(witness_block, runtime_block) != runtime_block:
            raise _Diverged(f"{witness_block} maps to two runtime blocks")

    def _runtime(self, witness_block: str) -> str:
        if witness_block not in self.blocks:
            raise _Diverged(f"{witness_block} was never placed by the runtime")
        return self.blocks[witness_block]

    def apply(self, e: dict[str, Any], nxt: dict[str, Any] | None) -> None:
        op, rid = e["op"], str(e.get("request", ""))
        if op == "start":
            self.cache.start(rid, e["namespace"])
        elif op in ("allocate", "hit"):
            self._grow(e, nxt)
        elif op == "append":
            pass  # the reference runtime seals atomically on allocation (checked there)
        elif op == "begin_read":
            if self.cache.held.get(rid, [""])[-1:] != [self._runtime(e["block"])]:
                raise _Diverged("the runtime reads only a request's newest block")
            self.cache.begin_read(rid)
        elif op == "end_read":
            if rid not in self.cache.reading:
                raise _Diverged(f"{rid} has no read in flight in the runtime")
            self.cache.end_read(rid)
        elif op in ("complete", "cancel", "preempt"):
            if rid not in self.cache.held:
                raise _Diverged(f"{rid} holds nothing in the runtime")
            self.cache.release(rid, op)
        elif not self.cache.evict_block(self._runtime(e["block"])):
            raise _Refused(f"the runtime refused evict({e['block']})")

    def _grow(self, e: dict[str, Any], nxt: dict[str, Any] | None) -> None:
        op = e["op"]
        if op == "allocate" and (
            nxt is None or nxt["op"] != "append" or nxt.get("block") != e["block"]
        ):
            raise _Diverged(
                "the runtime seals on allocation; the witness keeps the block open"
            )
        if e["request"] not in self.cache.held:
            raise _Diverged(f"{e['request']} was not started in the runtime")
        before = len(self.recorder.events)
        # An allocation's key is the one its append records.
        prefix = nxt["prefix"] if op == "allocate" and nxt is not None else e["prefix"]
        if not self.cache.grow(e["request"], prefix):
            raise _Diverged("the runtime had no free block")
        chosen = self.recorder.events[before]
        if chosen["op"] != op:
            raise _Diverged(
                f"the runtime chose {chosen['op']} where the witness has {op}"
            )
        self._bind(e["block"], chosen["block"])


def _replay_reference(witness: dict[str, Any], fault: str) -> dict[str, Any]:
    if witness["origin"]["kind"] in _REGISTERED:
        model = witness["origin"]["kind"].replace("_", " ")
        return _outcome(
            "unsupported",
            f"no qualified runtime mapping for the {model} (native traces are staged)",
        )
    if witness["origin"]["kind"] == "kv_model":
        events = model_events(witness)
        if isinstance(events, str):
            return _outcome("inconclusive", events)
        blocks = witness["bounds"]["blocks"]
    else:
        if witness["origin"]["profile"] != "metria-reference-v1":
            return _outcome(
                "unsupported",
                f"no qualified mapping for {witness['origin']['profile']}",
            )
        events = witness["operations"]
        blocks = len({e["block"] for e in events if "block" in e}) or 1
    runtime = {"profile": "metria-reference-v1", "fault": fault}
    try:
        recorder, _ = _run_reference(events, blocks, fault)
    except _Refused as refused:
        return _outcome("not_reproduced", str(refused), runtime=runtime)
    except _Diverged as diverged:
        return _outcome("inconclusive", str(diverged), runtime=runtime)
    report = kt.check_trace(
        {
            "schema": kt.TRACE_SCHEMA,
            "runtime": {
                "engine": "metria-reference-allocator",
                "version": kr.VERSION,
                "profile": "metria-reference-v1",
                "instrumentation": f"recorder-v{kr.VERSION}",
            },
            "capture": {"complete": True, "dropped_events": 0},
            "events": recorder.events,
        }
    )
    runtime["trace_sha256"] = report["trace_sha256"]
    if report["status"] == "counterexample":
        return _outcome(
            "reproduced_in_runtime",
            "the runtime's own trace violates the model",
            violations=report["violations"],
            runtime=runtime,
        )
    return _outcome("not_reproduced", "the runtime trace conforms", runtime=runtime)


def replay(
    witness: dict[str, Any],
    harness: str = "model",
    fault: str = "none",
    obligation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Replay a validated witness; the report never runs witness content."""

    witness = validate_witness(witness, obligation)
    if harness not in HARNESSES:
        raise CounterexampleError(f"harness must be one of {', '.join(HARNESSES)}")
    if fault not in kr.FAULTS:
        raise CounterexampleError(f"fault must be one of {', '.join(kr.FAULTS)}")
    result = (
        _replay_model(witness)
        if harness == "model"
        else _replay_reference(witness, fault)
    )
    report = {
        "schema": REPLAY_SCHEMA,
        "regression_id": witness["regression_id"],
        "witness_sha256": witness["witness_sha256"],
        "origin": witness["origin"],
        "violated": witness["violated"],
        "harness": harness,
        "operations": len(witness["operations"]),
        **result,
    }
    report["evidence"] = _evidence(report)
    report["reproduce"] = f"metria formal replay witness.json --harness {harness}" + (
        f" --fault {fault}" if harness == "reference" else ""
    )
    return report


def _evidence(report: dict[str, Any]) -> dict[str, list[str]]:
    observed = [report["reason"]] + list(report["violations"])
    inferred = []
    if report["outcome"] == "reproduced_in_model":
        inferred.append("a runtime that refines the model would show the same fault")
    elif report["outcome"] == "not_reproduced" and report["harness"] == "reference":
        inferred.append("this runtime build does not exhibit the witness's fault")
    elif report["outcome"] in ("inconclusive", "unsupported"):
        inferred.append("nothing about the runtime follows from this replay")
    return {"observed": observed, "inferred": inferred}


# --- minimization ---------------------------------------------------------------


def _ddmin(
    items: list[Any], keeps: Callable[[list[Any]], bool], budget: int
) -> tuple[list[Any], int, bool]:
    """Deterministic delta debugging (complements only); 1-minimal on success."""

    granularity, checks = 2, 0
    while len(items) >= 2:
        size = -(-len(items) // granularity)
        for start in range(0, len(items), size):
            candidate = items[:start] + items[start + size :]
            checks += 1
            if checks > budget:
                return items, checks - 1, True
            if candidate and keeps(candidate):
                items, granularity = candidate, max(granularity - 1, 2)
                break
        else:
            if granularity >= len(items):
                break
            granularity = min(len(items), granularity * 2)
    return items, checks, False


def minimize(
    witness: dict[str, Any], budget: int = 2000, preserve_fault: str | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Shrink a witness while the model harness still reaches the same violation.

    With ``preserve_fault``, every kept candidate must also reproduce on the
    reference runtime built with that fault, so minimization cannot trade
    runtime reproducibility for size.
    """

    witness = validate_witness(witness)
    if budget < 1:
        raise CounterexampleError("the minimization budget must be positive")
    if preserve_fault is not None and preserve_fault not in kr.FAULTS:
        raise CounterexampleError(f"fault must be one of {', '.join(kr.FAULTS)}")

    def keeps(operations: list[Any]) -> bool:
        trial = dict(witness, operations=operations)
        if trial["origin"]["kind"] == "kv_trace":
            trial["operations"] = _with_seq(operations)
            trial["bounds"] = {"events": len(operations)}
        if _replay_model(trial)["outcome"] != "reproduced_in_model":
            return False
        return preserve_fault is None or (
            _replay_reference(trial, preserve_fault)["outcome"]
            == "reproduced_in_runtime"
        )

    if not keeps(list(witness["operations"])):
        raise CounterexampleError(
            "the witness does not reproduce in the model harness"
            + (
                ""
                if preserve_fault is None
                else f" and on the {preserve_fault} runtime"
            )
        )
    kept, checks, exhausted = _ddmin(list(witness["operations"]), keeps, budget)
    smaller = {k: v for k, v in witness.items() if k != "witness_sha256"}
    smaller["operations"] = kept
    if witness["origin"]["kind"] == "kv_trace":
        smaller["operations"] = redact(kept)  # renumber and renormalize identifiers
        smaller["bounds"] = {"events": len(kept)}
    stats = {
        "before": len(witness["operations"]),
        "after": len(kept),
        "checks": checks,
        "budget_exhausted": exhausted,
    }
    return _seal(smaller), stats
