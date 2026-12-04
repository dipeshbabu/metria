"""Explicit-state model of a single-worker paged KV cache (#281, staged).

A small, versioned transition system over reference-counted cache blocks
with prefix reuse, in-flight reads and generation IDs. Breadth-first search
explores every reachable state within explicit bounds and checks safety
invariants in each one; a violation yields a *minimal* counterexample trace.

This is a **model-level** result about this abstraction. It is not a proof
about vLLM, llama.cpp or any engine; relating an engine to this model is
separate work (#282). Only safety on one worker is checked; liveness (that
requests eventually finish) needs fairness assumptions and is out of scope.

Actions per request: ``start`` (pick a compatibility namespace and token
sequence), ``allocate`` a fresh block for the next position, ``append``
(fill and seal it), ``hit`` (reuse a sealed block whose full key matches),
``begin_read``/``end_read`` (an in-flight read of a held block),
``complete``, ``cancel`` and ``preempt`` (release blocks); plus ``evict`` of
an unreferenced, unpinned sealed block.

Faulty variants (each must produce a counterexample):

* ``broken_refcount``: a prefix hit does not increment the reference count;
* ``premature_eviction``: eviction ignores reference counts;
* ``stale_reuse``: in-flight reads do not pin, and reallocation keeps the
  generation;
* ``incompatible_prefix``: prefix keys ignore the compatibility namespace.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, NamedTuple

MODEL_VERSION = "1"
VARIANTS = (
    "correct",
    "broken_refcount",
    "premature_eviction",
    "stale_reuse",
    "incompatible_prefix",
)
# Token sequences a request may follow; two share the prefix ("a",).
SEQUENCES = (("a", "a"), ("a", "b"))
NAMESPACES = (0, 1)


class Block(NamedTuple):
    allocated: bool
    sealed: bool
    refcount: int
    pins: int
    generation: int  # the implementation's reuse counter (a bug may not bump it)
    incarnation: int  # ghost: true allocation count, used only by the invariants
    key: tuple[Any, ...] | None  # (namespace, token prefix) once written


class Request(NamedTuple):
    status: str  # idle | active | finished
    namespace: int
    sequence: int  # index into SEQUENCES; -1 when idle
    held: tuple[int, ...]  # block per position
    reading: tuple[int, int] | None  # (block, incarnation) of an in-flight read


State = tuple[tuple[Block, ...], tuple[Request, ...]]


@dataclass(frozen=True)
class Bounds:
    requests: int = 2
    blocks: int = 2
    max_generation: int = 2
    max_states: int = 500_000

    def validate(self) -> None:
        if not 1 <= self.requests <= 3 or not 1 <= self.blocks <= 4:
            raise ValueError("bounds: 1-3 requests and 1-4 blocks")
        if not 1 <= self.max_generation <= 6 or self.max_states < 1:
            raise ValueError("bounds: generation 1-6 and a positive state limit")


def initial(bounds: Bounds) -> State:
    blocks = tuple(Block(False, False, 0, 0, 0, 0, None) for _ in range(bounds.blocks))
    requests = tuple(Request("idle", 0, -1, (), None) for _ in range(bounds.requests))
    return blocks, requests


def _key(variant: str, request: Request, position: int) -> tuple[Any, ...]:
    tokens = SEQUENCES[request.sequence][: position + 1]
    if variant == "incompatible_prefix":
        return (0, tokens)  # BUG: namespace dropped from the key
    return (request.namespace, tokens)


def _set(items: tuple[Any, ...], index: int, value: Any) -> tuple[Any, ...]:
    return items[:index] + (value,) + items[index + 1 :]


def _release(blocks: tuple[Block, ...], held: tuple[int, ...]) -> tuple[Block, ...]:
    for index in held:
        block = blocks[index]
        blocks = _set(blocks, index, block._replace(refcount=block.refcount - 1))
    return blocks


def successors(
    state: State, variant: str, bounds: Bounds
) -> Iterator[tuple[str, State]]:
    blocks, requests = state
    for r, request in enumerate(requests):
        if request.status == "idle":
            yield from _starts(state, r)
        elif request.status == "finished" and request.reading is not None:
            index, _ = request.reading
            finished = request._replace(reading=None)
            yield f"end_read(r{r},b{index})", (blocks, _set(requests, r, finished))
        elif request.status == "active":
            yield from _active(state, r, variant, bounds)
    for index, block in enumerate(blocks):
        unreferenced = block.refcount == 0 or variant == "premature_eviction"
        if block.allocated and block.sealed and unreferenced and block.pins == 0:
            freed = Block(False, False, 0, 0, block.generation, block.incarnation, None)
            yield f"evict(b{index})", (_set(blocks, index, freed), requests)


def _starts(state: State, r: int) -> Iterator[tuple[str, State]]:
    blocks, requests = state
    for namespace in NAMESPACES:
        for sequence in range(len(SEQUENCES)):
            started = Request("active", namespace, sequence, (), None)
            yield (
                f"start(r{r},ns{namespace},seq{sequence})",
                (blocks, _set(requests, r, started)),
            )


def _active(
    state: State, r: int, variant: str, bounds: Bounds
) -> Iterator[tuple[str, State]]:
    blocks, requests = state
    request = requests[r]
    position = len(request.held)
    length = len(SEQUENCES[request.sequence])
    last = request.held[-1] if request.held else None
    unsealed = last is not None and not blocks[last].sealed
    if position < length and not unsealed:
        yield from _grow(state, r, variant, bounds)
    if unsealed and last is not None:
        sealed = blocks[last]._replace(
            sealed=True, key=_key(variant, request, position - 1)
        )
        yield f"append(r{r},b{last})", (_set(blocks, last, sealed), requests)
    yield from _reads(state, r, variant)
    if request.reading is None or variant == "stale_reuse":
        yield from _releases(state, r, position == length and not unsealed)


def _reads(state: State, r: int, variant: str) -> Iterator[tuple[str, State]]:
    blocks, requests = state
    request = requests[r]
    pin = 0 if variant == "stale_reuse" else 1  # BUG in stale_reuse: reads don't pin
    if request.reading is None:
        for index in request.held:
            pinned = blocks[index]._replace(pins=blocks[index].pins + pin)
            reading = request._replace(reading=(index, blocks[index].incarnation))
            yield (
                f"begin_read(r{r},b{index})",
                (_set(blocks, index, pinned), _set(requests, r, reading)),
            )
        return
    index, _ = request.reading
    released = blocks[index]._replace(pins=blocks[index].pins - pin)
    yield (
        f"end_read(r{r},b{index})",
        (
            _set(blocks, index, released),
            _set(requests, r, request._replace(reading=None)),
        ),
    )


def _releases(state: State, r: int, complete: bool) -> Iterator[tuple[str, State]]:
    """Release a request's blocks. Correct models wait for in-flight reads;
    the stale_reuse bug releases while a read is still pending."""

    blocks, requests = state
    request = requests[r]
    done = _release(blocks, request.held)
    pending = request.reading
    if complete:
        yield (
            f"complete(r{r})",
            (done, _set(requests, r, Request("finished", 0, -1, (), pending))),
        )
    yield (
        f"cancel(r{r})",
        (done, _set(requests, r, Request("finished", 0, -1, (), pending))),
    )
    if pending is None:
        yield (
            f"preempt(r{r})",
            (done, _set(requests, r, Request("idle", 0, -1, (), None))),
        )


def _grow(
    state: State, r: int, variant: str, bounds: Bounds
) -> Iterator[tuple[str, State]]:
    blocks, requests = state
    request = requests[r]
    position = len(request.held)
    wanted = _key(variant, request, position)
    for index, block in enumerate(blocks):
        if (
            block.allocated
            and block.sealed
            and block.key == wanted
            and index not in request.held
        ):
            increment = 0 if variant == "broken_refcount" else 1
            shared = block._replace(refcount=block.refcount + increment)
            holding = request._replace(held=request.held + (index,))
            yield (
                f"hit(r{r},b{index})",
                (_set(blocks, index, shared), _set(requests, r, holding)),
            )
    for index, block in enumerate(blocks):
        if block.allocated:
            continue
        if block.incarnation >= bounds.max_generation:
            continue  # bound: each block is allocated at most max_generation times
        generation = (
            block.generation if variant == "stale_reuse" else block.generation + 1
        )
        fresh = Block(True, False, 1, 0, generation, block.incarnation + 1, None)
        holding = request._replace(held=request.held + (index,))
        yield (
            f"allocate(r{r},b{index})",
            (_set(blocks, index, fresh), _set(requests, r, holding)),
        )


def violations(state: State, variant: str) -> list[str]:
    blocks, requests = state
    found = []
    holders = [0] * len(blocks)
    for r, request in enumerate(requests):
        for position, index in enumerate(request.held):
            if not 0 <= index < len(blocks):
                found.append(f"invalid_address: r{r} holds b{index}")
                continue
            holders[index] += 1
            block = blocks[index]
            if not block.allocated:
                found.append(f"use_after_reclaim: r{r} holds freed b{index}")
            elif block.sealed and block.key != _key("correct", request, position):
                found.append(
                    f"incompatible_reuse: r{r} position {position} uses b{index}"
                )
        if request.reading is not None:
            index, incarnation = request.reading
            block = blocks[index]
            if block.incarnation != incarnation or not block.allocated:
                found.append(
                    f"stale_read: r{r} reads b{index} (allocation {incarnation})"
                )
    for index, block in enumerate(blocks):
        if block.allocated and block.refcount != holders[index]:
            found.append(
                f"refcount_mismatch: b{index} count {block.refcount} holders {holders[index]}"
            )
        if block.refcount > 1 and not block.sealed:
            found.append(f"mutable_shared_block: b{index}")
        if not block.allocated and (holders[index] or block.pins):
            found.append(f"reclaimed_while_live: b{index}")
    return found


def check(variant: str = "correct", bounds: Bounds | None = None) -> dict[str, Any]:
    """Breadth-first exploration; returns status, counts and any minimal trace."""

    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {', '.join(VARIANTS)}")
    bounds = bounds or Bounds()
    bounds.validate()
    root = initial(bounds)
    parents: dict[State, tuple[State | None, str]] = {root: (None, "init")}
    queue = deque([root])
    transitions = 0
    while queue:
        state = queue.popleft()
        broken = violations(state, variant)
        if broken:
            return _report(
                variant,
                bounds,
                "violated",
                len(parents),
                transitions,
                broken,
                _trace(parents, state),
            )
        for action, following in successors(state, variant, bounds):
            transitions += 1
            if following in parents:
                continue
            if len(parents) >= bounds.max_states:
                return _report(
                    variant,
                    bounds,
                    "incomplete",
                    len(parents),
                    transitions,
                    [],
                    None,
                )
            parents[following] = (state, action)
            queue.append(following)
    return _report(variant, bounds, "holds", len(parents), transitions, [], None)


def _trace(parents: dict[State, tuple[State | None, str]], state: State) -> list[str]:
    actions = []
    current: State | None = state
    while current is not None:
        previous, action = parents[current]
        actions.append(action)
        current = previous
    return list(reversed(actions))


def _report(
    variant: str,
    bounds: Bounds,
    status: str,
    states: int,
    transitions: int,
    broken: list[str],
    trace: list[str] | None,
) -> dict[str, Any]:
    return {
        "schema": "metria.kv_cache_model_check.v1",
        "model_version": MODEL_VERSION,
        "variant": variant,
        "bounds": {
            "requests": bounds.requests,
            "blocks": bounds.blocks,
            "max_generation": bounds.max_generation,
            "sequences": [list(s) for s in SEQUENCES],
            "namespaces": list(NAMESPACES),
            "max_states": bounds.max_states,
        },
        "status": status,
        "exploration": "complete"
        if status == "holds"
        else (
            "stopped at violation" if status == "violated" else "state limit reached"
        ),
        "states": states,
        "transitions": transitions,
        "violations": broken,
        "counterexample": trace,
    }


_SPEC = (
    "Single-worker paged KV cache, model version 1. In every reachable state: "
    "held block addresses are valid; each allocated block's reference count "
    "equals the number of requests holding it; no freed block is held or "
    "pinned; every in-flight read targets the same allocation it started on; "
    "a block with more than one holder is sealed (immutable); and a request "
    "holds at each position only a block whose key is its own namespace and "
    "token prefix."
)


def documents(report: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Formal obligation and result (#276) for a model-check report."""

    import hashlib

    from .contracts import (
        canonical_json,
        obligation_digest,
        validate_obligation,
        validate_result,
    )

    bounds = report["bounds"]
    duty = validate_obligation(
        {
            "schema": "metria.formal_obligation.v1",
            "obligation_id": f"kv.cache-safety.{report['variant'].replace('_', '-')}",
            "property_id": "kv_cache.single_worker_safety",
            "property_version": MODEL_VERSION,
            "subject": {
                "scope": "model",
                "ref": f"metria.formal.kv_model ({report['variant']})",
            },
            "spec_sha256": hashlib.sha256(_SPEC.encode()).hexdigest(),
            "assumptions": [
                {
                    "id": "single-worker",
                    "statement": "One scheduler mutates the cache; actions are atomic.",
                },
                {
                    "id": "keys-exact",
                    "statement": "Prefix keys are compared exactly; hash collisions are not modelled.",
                },
                {
                    "id": "safety-only",
                    "statement": "Only safety is checked; liveness needs fairness assumptions.",
                },
            ],
            "domain": {
                "kind": "finite_state",
                "description": (
                    f"{bounds['requests']} requests, {bounds['blocks']} blocks, at most "
                    f"{bounds['max_generation']} allocations per block, sequences "
                    f"{bounds['sequences']}, namespaces {bounds['namespaces']}"
                ),
            },
        }
    )
    status = {"holds": "PROVED", "violated": "COUNTEREXAMPLE", "incomplete": "UNKNOWN"}[
        report["status"]
    ]
    result: dict[str, Any] = {
        "schema": "metria.formal_result.v1",
        "obligation_id": duty["obligation_id"],
        "obligation_sha256": obligation_digest(duty),
        "status": status,
        "strength": "exhaustive" if status == "PROVED" else "none",
        "scope": "model",
        "backend": {"name": "metria-kv-model-bfs", "version": MODEL_VERSION},
        "trust": "trusted_solver",
        "evidence_sha256": hashlib.sha256(canonical_json(report).encode()).hexdigest(),
        "assumption_witness": {
            "status": "justified",
            "justification": "The initial state (empty cache, idle requests) satisfies every "
            "assumption and is reachable.",
        },
    }
    if status == "COUNTEREXAMPLE":
        result["counterexample_sha256"] = hashlib.sha256(
            canonical_json(report["counterexample"]).encode()
        ).hexdigest()
    return duty, validate_result(result)
