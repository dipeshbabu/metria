"""Runtime-to-specification correspondence for the KV cache (#282, staged).

Replays an ordered trace of cache events recorded by an instrumented runtime
against the transition relation of the single-worker cache model (#281).
Every event must be an *enabled* transition of the correct model from the
state the earlier events produced; observed metadata (reference counts and
generations) must agree with the model's state; and the model's invariants
must hold at the end.

Results are deliberately narrow:

* **conforms** means this one observed trace is a behaviour of the model. It
  is evidence about one run (``scope: operation``), never a proof that the
  implementation refines the model;
* **incomplete** traces (capture not complete, dropped events, sequence
  gaps) can never satisfy a trace requirement, even if replay finds no fault;
* **counterexample** names the first event the model does not allow;
* **unsupported** means the runtime profile's adapter has not been qualified
  to capture every required field, so its traces are not evidence yet.

Abstraction (documented in ``artifacts/formal/kv-trace/README.md``): request
and block identifiers are opaque and unbounded; a prefix key is the recorded
``(namespace, prefix)`` pair, compared exactly; one event is one atomic
transition at the runtime's linearization point; ``complete`` and ``cancel``
are not distinguished because a trace does not carry the request length.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from .kv_model import MODEL_VERSION

TRACE_SCHEMA = "metria.kv_cache_trace.v1"
CHECK_SCHEMA = "metria.kv_cache_trace_check.v1"
CHECKER_VERSION = "1"
MAX_EVENTS = 1_000_000
_MAX_ID = 128

_REQUIRED: dict[str, frozenset[str]] = {
    "start": frozenset({"request", "namespace"}),
    "allocate": frozenset({"request", "block"}),
    "append": frozenset({"request", "block", "prefix"}),
    "hit": frozenset({"request", "block", "prefix"}),
    "begin_read": frozenset({"request", "block"}),
    "end_read": frozenset({"request", "block"}),
    "complete": frozenset({"request"}),
    "cancel": frozenset({"request"}),
    "preempt": frozenset({"request"}),
    "evict": frozenset({"block"}),
}
# Observed metadata an adapter may record after the event.
_OBSERVED = frozenset({"refcount", "generation"})

# Runtime profiles. Only a qualified adapter's traces count as evidence.
PROFILES: dict[str, dict[str, str]] = {
    "metria-reference-v1": {
        "status": "qualified",
        "description": "Metria's instrumented CPU reference allocator; records "
        "every transition with reference counts and generations.",
    },
    "vllm-v1-block-pool": {
        "status": "staged",
        "description": "vLLM v1 BlockPool / KVCacheManager mapping is documented; "
        "the adapter is not yet qualified on retained engine evidence.",
    },
}


class TraceError(ValueError):
    """A trace document is malformed."""


class _Violation(Exception):
    pass


def _ident(value: Any, where: str) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise TraceError(f"{where} must be a string or integer identifier")
    text = str(value)
    if not text or len(text) > _MAX_ID or (isinstance(value, int) and value < 0):
        raise TraceError(
            f"{where} must be a non-empty identifier of at most {_MAX_ID} characters"
        )
    return text


def _count(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TraceError(f"{where} must be a non-negative integer")
    return value


def _text(row: dict[str, Any], name: str, where: str) -> str:
    value = row.get(name)
    if not isinstance(value, str) or not value or len(value) > 200:
        raise TraceError(f"{where}.{name} must be a non-empty string")
    return value


def _event(value: Any, index: int) -> dict[str, Any]:
    where = f"events[{index}]"
    if not isinstance(value, dict):
        raise TraceError(f"{where} must be an object")
    op = value.get("op")
    if op not in _REQUIRED:
        raise TraceError(f"{where}.op must be one of {', '.join(sorted(_REQUIRED))}")
    required = _REQUIRED[op]
    unknown = set(value) - required - _OBSERVED - {"seq", "op"}
    if unknown:
        raise TraceError(f"{where} has unknown fields: {', '.join(sorted(unknown))}")
    missing = required - set(value)
    if missing:
        raise TraceError(f"{where} ({op}) is missing {', '.join(sorted(missing))}")
    event: dict[str, Any] = {"seq": _count(value.get("seq"), f"{where}.seq"), "op": op}
    for name in sorted(required):
        event[name] = (
            _ident(value[name], f"{where}.{name}")
            if name != "prefix"
            else _prefix(value[name], where)
        )
    for name in sorted(_OBSERVED & set(value)):
        # Observed metadata is whatever the runtime held, so a faulty engine's
        # negative count is recorded as-is and then fails the comparison.
        observed = value[name]
        if isinstance(observed, bool) or not isinstance(observed, int):
            raise TraceError(f"{where}.{name} must be an integer")
        event[name] = observed
    return event


def _prefix(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 512:
        raise TraceError(
            f"{where}.prefix must be a non-empty string of at most 512 characters"
        )
    return value


def validate_trace(value: Any) -> dict[str, Any]:
    """Validate and normalize a trace; events are returned in sequence order."""

    if not isinstance(value, dict) or value.get("schema") != TRACE_SCHEMA:
        raise TraceError(f"trace schema must be {TRACE_SCHEMA}")
    unknown = set(value) - {"schema", "runtime", "capture", "events"}
    if unknown:
        raise TraceError(f"trace has unknown fields: {', '.join(sorted(unknown))}")
    runtime, capture, events = (
        value.get("runtime"),
        value.get("capture"),
        value.get("events"),
    )
    if not isinstance(runtime, dict) or set(runtime) != {
        "engine",
        "version",
        "profile",
        "instrumentation",
    }:
        raise TraceError(
            "runtime must have exactly engine, version, profile and instrumentation"
        )
    if not isinstance(capture, dict) or set(capture) != {"complete", "dropped_events"}:
        raise TraceError("capture must have exactly complete and dropped_events")
    if not isinstance(capture["complete"], bool):
        raise TraceError("capture.complete must be a boolean")
    if not isinstance(events, list) or len(events) > MAX_EVENTS:
        raise TraceError(f"events must be a list of at most {MAX_EVENTS} events")
    ordered = sorted(
        (_event(e, i) for i, e in enumerate(events)), key=lambda e: e["seq"]
    )
    for before, after in zip(ordered, ordered[1:], strict=False):
        if before["seq"] == after["seq"]:
            raise TraceError(f"duplicate event sequence number {after['seq']}")
    return {
        "schema": TRACE_SCHEMA,
        "runtime": {k: _text(runtime, k, "runtime") for k in sorted(runtime)},
        "capture": {
            "complete": capture["complete"],
            "dropped_events": _count(
                capture["dropped_events"], "capture.dropped_events"
            ),
        },
        "events": ordered,
    }


@dataclass
class _Block:
    allocated: bool = False
    sealed: bool = False
    refcount: int = 0
    pins: int = 0
    incarnation: int = 0
    key: tuple[str, str] | None = None
    generation: int | None = None  # observed generation of the current allocation
    generations: set[int] = field(default_factory=set)


@dataclass
class _Request:
    status: str = "idle"
    namespace: str = ""
    held: list[str] = field(default_factory=list)
    keys: list[tuple[str, str] | None] = field(default_factory=list)
    reading: tuple[str, int] | None = None


@dataclass
class _State:
    blocks: dict[str, _Block] = field(default_factory=dict)
    requests: dict[str, _Request] = field(default_factory=dict)


def _active(state: _State, rid: str, label: str) -> _Request:
    request = state.requests.get(rid)
    if request is None or request.status != "active":
        status = "unknown" if request is None else request.status
        raise _Violation(
            f"transition_not_enabled: {label} while the request is {status}"
        )
    return request


def _ready(state: _State, request: _Request, label: str) -> None:
    if request.held and not state.blocks[request.held[-1]].sealed:
        raise _Violation(
            f"transition_not_enabled: {label} before the open block is sealed"
        )


def _live(state: _State, bid: str, label: str) -> _Block:
    block = state.blocks.get(bid)
    if block is None or not block.allocated:
        raise _Violation(f"use_after_reclaim: {label} uses a free block")
    return block


def _start(state: _State, e: dict[str, Any], label: str) -> None:
    request = state.requests.get(e["request"])
    if request is not None and request.status != "idle":
        raise _Violation(
            f"transition_not_enabled: {label} while the request is {request.status}"
        )
    state.requests[e["request"]] = _Request("active", e["namespace"])


def _allocate(state: _State, e: dict[str, Any], label: str) -> None:
    request = _active(state, e["request"], label)
    _ready(state, request, label)
    block = state.blocks.setdefault(e["block"], _Block())
    if block.allocated:
        raise _Violation(f"double_allocation: {label} takes an allocated block")
    block.allocated, block.sealed, block.refcount, block.pins = True, False, 1, 0
    block.incarnation += 1
    block.key, block.generation = None, None
    request.held.append(e["block"])
    request.keys.append(None)


def _append(state: _State, e: dict[str, Any], label: str) -> None:
    request = _active(state, e["request"], label)
    if not request.held or request.held[-1] != e["block"]:
        raise _Violation(
            f"transition_not_enabled: {label} is not the request's open block"
        )
    block = _live(state, e["block"], label)
    if block.sealed:
        raise _Violation(f"mutable_shared_block: {label} writes a sealed block")
    block.sealed = True
    block.key = request.keys[-1] = (request.namespace, e["prefix"])


def _hit(state: _State, e: dict[str, Any], label: str) -> None:
    request = _active(state, e["request"], label)
    _ready(state, request, label)
    block = _live(state, e["block"], label)
    if not block.sealed:
        raise _Violation(f"mutable_shared_block: {label} shares an unsealed block")
    if e["block"] in request.held:
        raise _Violation(f"transition_not_enabled: {label} already holds the block")
    wanted = (request.namespace, e["prefix"])
    if block.key != wanted:
        raise _Violation(
            f"incompatible_reuse: {label} keyed {block.key} is reused for {wanted}"
        )
    block.refcount += 1
    request.held.append(e["block"])
    request.keys.append(wanted)


def _begin_read(state: _State, e: dict[str, Any], label: str) -> None:
    released = state.requests.get(e["request"])
    if released is not None and released.status != "active":
        # Its blocks were released: any block-table entry it still uses is stale.
        raise _Violation(f"stale_read: {label} after the request released its blocks")
    request = _active(state, e["request"], label)
    if request.reading is not None:
        raise _Violation(f"transition_not_enabled: {label} while a read is in flight")
    if e["block"] not in request.held:
        raise _Violation(f"stale_read: {label} reads a block the request does not hold")
    block = _live(state, e["block"], label)
    block.pins += 1
    request.reading = (e["block"], block.incarnation)


def _end_read(state: _State, e: dict[str, Any], label: str) -> None:
    request = state.requests.get(e["request"])
    if request is None or request.reading is None or request.reading[0] != e["block"]:
        raise _Violation(
            f"transition_not_enabled: {label} without a matching begin_read"
        )
    block = state.blocks[e["block"]]
    if not block.allocated or block.incarnation != request.reading[1]:
        raise _Violation(f"stale_read: {label} finished on a reclaimed or reused block")
    block.pins -= 1
    request.reading = None


def _release(state: _State, e: dict[str, Any], label: str) -> None:
    request = _active(state, e["request"], label)
    if request.reading is not None:
        raise _Violation(f"release_during_read: {label} while a read is in flight")
    for bid in request.held:
        state.blocks[bid].refcount -= 1
    status = "idle" if e["op"] == "preempt" else "finished"
    state.requests[e["request"]] = _Request(status)


def _evict(state: _State, e: dict[str, Any], label: str) -> None:
    block = state.blocks.get(e["block"])
    if block is None or not block.allocated or not block.sealed:
        raise _Violation(f"transition_not_enabled: {label} of a free or open block")
    if block.refcount or block.pins:
        raise _Violation(
            f"reclaimed_while_live: {label} with refcount {block.refcount}, pins {block.pins}"
        )
    block.allocated, block.sealed, block.key, block.generation = (
        False,
        False,
        None,
        None,
    )


_STEPS: dict[str, Callable[[_State, dict[str, Any], str], None]] = {
    "start": _start,
    "allocate": _allocate,
    "append": _append,
    "hit": _hit,
    "begin_read": _begin_read,
    "end_read": _end_read,
    "complete": _release,
    "cancel": _release,
    "preempt": _release,
    "evict": _evict,
}


def _observed(state: _State, e: dict[str, Any], label: str) -> None:
    """Compare adapter-recorded metadata with the model's state."""

    if "block" not in e:
        return
    block = state.blocks[e["block"]]
    if "refcount" in e and e["refcount"] != block.refcount:
        raise _Violation(
            f"refcount_mismatch: {label} observed {e['refcount']}, model {block.refcount}"
        )
    if "generation" not in e:
        return
    generation = e["generation"]
    if e["op"] == "allocate":
        if generation in block.generations:
            raise _Violation(
                f"generation_not_bumped: {label} reuses generation {generation}"
            )
        block.generations.add(generation)
        block.generation = generation
    elif block.generation is not None and generation != block.generation:
        raise _Violation(
            f"stale_read: {label} sees generation {generation}, current {block.generation}"
        )


def invariants(state: _State) -> list[str]:
    """The model's state invariants (#281), over unbounded identifiers."""

    found = []
    holders: dict[str, int] = {}
    for rid, request in sorted(state.requests.items()):
        for position, bid in enumerate(request.held):
            holders[bid] = holders.get(bid, 0) + 1
            block = state.blocks[bid]
            if not block.allocated:
                found.append(f"use_after_reclaim: {rid} holds freed {bid}")
            elif block.sealed and block.key != request.keys[position]:
                found.append(
                    f"incompatible_reuse: {rid} position {position} uses {bid}"
                )
    for bid, block in sorted(state.blocks.items()):
        if block.allocated and block.refcount != holders.get(bid, 0):
            found.append(
                f"refcount_mismatch: {bid} count {block.refcount} holders {holders.get(bid, 0)}"
            )
        if block.refcount > 1 and not block.sealed:
            found.append(f"mutable_shared_block: {bid}")
        if not block.allocated and (holders.get(bid) or block.pins):
            found.append(f"reclaimed_while_live: {bid}")
    return found


class _Names:
    """Normalize opaque runtime identifiers to r0, r1, ... and b0, b1, ..."""

    def __init__(self) -> None:
        self.ids: dict[tuple[str, str], str] = {}

    def __call__(self, kind: str, value: str) -> str:
        key = (kind, value)
        if key not in self.ids:
            self.ids[key] = f"{kind}{sum(1 for k in self.ids if k[0] == kind)}"
        return self.ids[key]

    def label(self, e: dict[str, Any]) -> str:
        args = [self("r", e["request"])] if "request" in e else []
        if "block" in e:
            args.append(self("b", e["block"]))
        return f"{e['op']}({','.join(args)})"


def _gaps(events: Iterable[dict[str, Any]]) -> int:
    expected, missing = 0, 0
    for e in events:
        missing += e["seq"] - expected
        expected = e["seq"] + 1
    return missing


def check_trace(value: Any) -> dict[str, Any]:
    """Replay a trace against the model; returns a ``kv_cache_trace_check`` report."""

    from .contracts import canonical_json

    trace = validate_trace(value)
    events = trace["events"]
    names, state, history = _Names(), _State(), []
    violations: list[str] = []
    for e in events:
        label = f"seq {e['seq']}: {names.label(e)}"
        history.append(label)
        try:
            _STEPS[e["op"]](state, e, label)
            _observed(state, e, label)
        except _Violation as broken:
            violations.append(str(broken).replace(label, names.label(e)))
            break
    else:
        violations = invariants(state)
    missing = _gaps(events)
    capture = trace["capture"]
    incomplete = [
        reason
        for reason, bad in (
            ("capture is not marked complete", not capture["complete"]),
            (
                f"{capture['dropped_events']} events dropped",
                capture["dropped_events"] > 0,
            ),
            (f"{missing} sequence numbers missing", missing > 0),
            ("no events", not events),
        )
        if bad
    ]
    profile = PROFILES.get(trace["runtime"]["profile"])
    if profile is None or profile["status"] != "qualified":
        status = "unsupported"
    elif incomplete:
        status = "incomplete"
    else:
        status = "counterexample" if violations else "conforms"
    return {
        "schema": CHECK_SCHEMA,
        "checker_version": CHECKER_VERSION,
        "model_version": MODEL_VERSION,
        "trace_sha256": hashlib.sha256(canonical_json(trace).encode()).hexdigest(),
        "runtime": trace["runtime"],
        "profile_status": "unknown" if profile is None else profile["status"],
        "status": status,
        "events": len(events),
        "replayed": len(history),
        "completeness": {"complete": not incomplete, "reasons": incomplete},
        "violations": violations,
        "counterexample": history[-12:] if violations else None,
        "requests": len(state.requests),
        "blocks": len(state.blocks),
    }


_SPEC = (
    "KV-cache trace conformance, checker version 1, against single-worker cache "
    "model version 1. Every recorded event is an enabled transition of the correct "
    "model from the state produced by the preceding events (sequence order); "
    "recorded reference counts and generations agree with the model; the model's "
    "invariants hold at the end; and the capture is complete with no sequence gaps."
)


def documents(report: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Formal obligation and result (#276) for one trace check.

    Trace conformance is about one observed run (``scope: operation``) and is
    bounded by the events seen; it never claims implementation refinement.
    """

    from .contracts import (
        canonical_json,
        obligation_digest,
        validate_obligation,
        validate_result,
    )

    runtime = report["runtime"]
    events = max(report["events"], 1)
    duty = validate_obligation(
        {
            "schema": "metria.formal_obligation.v1",
            "obligation_id": f"kv.trace-conformance.{report['trace_sha256'][:16]}",
            "property_id": "kv_cache.trace_conformance",
            "property_version": CHECKER_VERSION,
            "subject": {
                "scope": "operation",
                "ref": f"{runtime['engine']} {runtime['version']} ({runtime['profile']}, "
                f"{runtime['instrumentation']}) trace {report['trace_sha256']}",
            },
            "spec_sha256": hashlib.sha256(_SPEC.encode()).hexdigest(),
            "assumptions": [
                {
                    "id": "linearizable-events",
                    "statement": "Each event is recorded once, atomically, at the "
                    "transition's linearization point on a single worker.",
                },
                {
                    "id": "keys-as-recorded",
                    "statement": "Prefix keys are compared as recorded; hash "
                    "collisions inside the runtime are not detected.",
                },
            ],
            "domain": {
                "kind": "bounded",
                "description": f"one observed trace of {report['events']} events",
                "bound": events,
            },
        }
    )
    status = {
        "conforms": "BOUNDED_PASS",
        "counterexample": "COUNTEREXAMPLE",
        "incomplete": "UNKNOWN",
        "unsupported": "UNSUPPORTED",
    }[report["status"]]
    result: dict[str, Any] = {
        "schema": "metria.formal_result.v1",
        "obligation_id": duty["obligation_id"],
        "obligation_sha256": obligation_digest(duty),
        "status": status,
        "strength": "bounded" if status == "BOUNDED_PASS" else "none",
        "scope": "operation",
        "backend": {"name": "metria-kv-trace-replay", "version": CHECKER_VERSION},
        "trust": "trusted_solver",
        "evidence_sha256": hashlib.sha256(canonical_json(report).encode()).hexdigest(),
        "assumption_witness": {
            "status": "justified",
            "justification": "Replay starts from the model's initial state (empty "
            "cache, no requests), which satisfies every assumption.",
        },
    }
    if status == "BOUNDED_PASS":
        result["bound"] = events
    if status == "COUNTEREXAMPLE":
        result["counterexample_sha256"] = hashlib.sha256(
            canonical_json(report["counterexample"]).encode()
        ).hexdigest()
    return duty, validate_result(result)
