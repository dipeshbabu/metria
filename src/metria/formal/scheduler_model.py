"""Explicit-state model of single-worker scheduling and request lifecycle (#288).

Requests are admitted into a queue. The scheduler admits them into a bounded
batch (prefill, then decode), allocating KV blocks from a bounded pool.
Running requests may be preempted (their blocks are freed and they are
re-queued), and they may complete, fail, or be cancelled. A cancel is a
client request that the scheduler later acknowledges. Breadth-first search
explores every reachable state within the bounds, checks the safety
invariants in each one, and returns a *minimal* counterexample when one is
violated.

**Safety invariants:**

* each request is terminal (completed, cancelled or failed) at most once;
* no token is produced for a request after its cancellation is acknowledged;
* blocks are conserved: every block is free or owned by exactly one running
  request, and only running requests hold blocks;
* no request uses a freed or foreign block;
* every produced token is delivered to the request that produced it;
* the batch never exceeds its capacity, and no request exceeds its length;
* there is no deadlock: some non-terminal request can always move again
  without client action.

**Not claimed:** liveness (eventual completion) depends on scheduler
fairness and on the environment; it is a stated assumption here, never a
result. No latency or throughput guarantee is made, and results are about
this model (#281's cache invariants are linked, not re-proved here).

Faulty variants (each must produce a counterexample):

* ``duplicate_completion``: completion does not check that the request is
  still running;
* ``cancel_race``: a decode step in flight still runs after the cancel is
  acknowledged;
* ``token_misassociation``: decode delivers to the first running slot;
* ``resource_leak``: cancellation does not free the request's blocks;
* ``use_after_free``: preemption frees blocks but the request keeps them.
"""

from __future__ import annotations

import hashlib
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, NamedTuple

MODEL_VERSION = "1"
VARIANTS = (
    "correct",
    "duplicate_completion",
    "cancel_race",
    "token_misassociation",
    "resource_leak",
    "use_after_free",
)
TERMINAL = ("completed", "cancelled", "failed")
RUNNING = ("prefill", "decode")
_DEADLOCK = "deadlock: a request can no longer progress without client action"


class Req(NamedTuple):
    status: str  # new | queued | prefill | decode | completed | cancelled | failed
    tokens: int  # tokens produced for this request
    blocks: tuple[int, ...]  # blocks the request believes it holds
    cancel_requested: bool
    terminal_events: int
    after_ack: int  # tokens produced after the cancel was acknowledged
    misdelivered: int  # tokens this request produced that went elsewhere
    received: int  # tokens delivered to this request


State = tuple[tuple[Req, ...], tuple[int, ...]]  # (requests, owner per block; -1 free)


@dataclass(frozen=True)
class Bounds:
    requests: int = 3
    blocks: int = 3
    batch: int = 2
    length: int = 2
    max_states: int = 500_000

    def validate(self) -> None:
        if not 1 <= self.requests <= 3 or not 1 <= self.blocks <= 4:
            raise ValueError("bounds: 1-3 requests and 1-4 blocks")
        if not 1 <= self.batch <= 3 or not 1 <= self.length <= 3:
            raise ValueError("bounds: batch 1-3 and length 1-3")
        if self.max_states < 1:
            raise ValueError("bounds: a positive state limit")


def initial(bounds: Bounds) -> State:
    request = Req("new", 0, (), False, 0, 0, 0, 0)
    return (request,) * bounds.requests, (-1,) * bounds.blocks


def _set(items: tuple[Any, ...], index: int, value: Any) -> tuple[Any, ...]:
    return items[:index] + (value,) + items[index + 1 :]


def _needed(tokens: int) -> int:
    """KV blocks a request needs to produce its next token (one per two tokens)."""

    return 1 + tokens // 2


def _free(owners: tuple[int, ...], blocks: tuple[int, ...], r: int) -> tuple[int, ...]:
    for block in blocks:
        if owners[block] == r:
            owners = _set(owners, block, -1)
    return owners


def _take(owners: tuple[int, ...], r: int) -> tuple[tuple[int, ...], int] | None:
    for block, owner in enumerate(owners):
        if owner == -1:
            return _set(owners, block, r), block
    return None


def successors(
    state: State, variant: str, bounds: Bounds
) -> Iterator[tuple[str, State]]:
    requests, owners = state
    running = sum(1 for q in requests if q.status in RUNNING)
    for r, req in enumerate(requests):
        if req.status == "new":
            queued = req._replace(status="queued")
            yield f"admit(r{r})", (_set(requests, r, queued), owners)
        active = req.status not in TERMINAL and req.status != "new"
        if active and not req.cancel_requested:
            asked = req._replace(cancel_requested=True)
            yield f"cancel(r{r})", (_set(requests, r, asked), owners)
        if req.status == "queued" and running < bounds.batch:
            taken = _take(owners, r)
            if taken is not None:
                started = req._replace(status="prefill", blocks=(taken[1],))
                yield f"schedule(r{r})", (_set(requests, r, started), taken[0])
        yield from _running(state, r, variant, bounds)
        if req.cancel_requested and req.status not in TERMINAL:
            yield _acknowledge(state, r, variant)
        if variant == "duplicate_completion" and req.status == "completed":
            again = req._replace(terminal_events=req.terminal_events + 1)
            yield f"complete(r{r})", (_set(requests, r, again), owners)


def _deliver(requests: tuple[Req, ...], r: int, variant: str) -> tuple[Req, ...]:
    """Record a produced token, delivered to its owner (or a wrong slot)."""

    target = r
    if variant == "token_misassociation":
        target = next(i for i, q in enumerate(requests) if q.status in RUNNING)
    producer = requests[r]
    after = 1 if producer.status in TERMINAL else 0
    produced = producer._replace(
        tokens=producer.tokens + 1,
        after_ack=producer.after_ack + after,
        misdelivered=producer.misdelivered + (target != r),
    )
    requests = _set(requests, r, produced)
    receiver = requests[target]
    return _set(requests, target, receiver._replace(received=receiver.received + 1))


def _decode(
    state: State, r: int, variant: str, bounds: Bounds
) -> Iterator[tuple[str, State]]:
    requests, owners = state
    req = requests[r]
    if req.tokens >= bounds.length:
        return
    grown_owners, blocks = owners, req.blocks
    if len(blocks) < _needed(req.tokens):
        taken = _take(owners, r)
        if taken is not None:
            grown_owners, blocks = taken[0], blocks + (taken[1],)
    if len(blocks) >= _needed(req.tokens):
        grown = _set(requests, r, req._replace(blocks=blocks))
        yield f"decode(r{r})", (_deliver(grown, r, variant), grown_owners)


def _running(
    state: State, r: int, variant: str, bounds: Bounds
) -> Iterator[tuple[str, State]]:
    requests, owners = state
    req = requests[r]
    if variant == "cancel_race" and req.status == "cancelled":
        # BUG: a decode step already in flight still runs after the ack.
        if 0 < req.tokens < bounds.length:  # it was decoding when acknowledged
            yield f"decode(r{r})", (_deliver(requests, r, variant), owners)
        return
    if req.status == "prefill":
        decoding = req._replace(status="decode")
        yield f"prefill(r{r})", (_set(requests, r, decoding), owners)
        return
    if req.status != "decode":
        return
    yield from _decode(state, r, variant, bounds)
    freed = _free(owners, req.blocks, r)
    if req.tokens == bounds.length:
        done = req._replace(
            status="completed", blocks=(), terminal_events=req.terminal_events + 1
        )
        yield f"complete(r{r})", (_set(requests, r, done), freed)
    keep = req.blocks if variant == "use_after_free" else ()
    preempted = req._replace(status="queued", blocks=keep)
    yield f"preempt(r{r})", (_set(requests, r, preempted), freed)
    failed = req._replace(
        status="failed", blocks=(), terminal_events=req.terminal_events + 1
    )
    yield f"fail(r{r})", (_set(requests, r, failed), freed)


def _acknowledge(state: State, r: int, variant: str) -> tuple[str, State]:
    requests, owners = state
    req = requests[r]
    leaky = variant == "resource_leak"
    kept = req.blocks if leaky else ()
    freed = owners if leaky else _free(owners, req.blocks, r)
    cancelled = req._replace(
        status="cancelled", blocks=kept, terminal_events=req.terminal_events + 1
    )
    return f"ack_cancel(r{r})", (_set(requests, r, cancelled), freed)


def _request_violations(
    r: int, req: Req, owners: tuple[int, ...], bounds: Bounds
) -> list[str]:
    found = []
    if req.terminal_events > 1:
        found.append(f"duplicate_terminal: r{r} terminated {req.terminal_events} times")
    if req.after_ack:
        found.append(
            f"execution_after_cancel: r{r} produced {req.after_ack} after the ack"
        )
    if req.misdelivered or req.received != req.tokens:
        found.append(
            f"token_misassociation: r{r} produced {req.tokens}, received {req.received}"
        )
    if req.tokens > bounds.length:
        found.append(f"length_exceeded: r{r}")
    for block in req.blocks:
        if owners[block] != r:
            found.append(f"use_after_free: r{r} uses b{block} owned by {owners[block]}")
    if req.blocks and req.status not in RUNNING:
        found.append(f"blocks_held_while_{req.status}: r{r}")
    return found


def violations(state: State, bounds: Bounds) -> list[str]:
    requests, owners = state
    found = []
    for r, req in enumerate(requests):
        found += _request_violations(r, req, owners, bounds)
    for block, owner in enumerate(owners):
        holder = requests[owner] if owner != -1 else None
        if holder is not None and (
            holder.status not in RUNNING or block not in holder.blocks
        ):
            found.append(f"resource_leak: b{block} owned by r{owner} ({holder.status})")
    running = sum(1 for q in requests if q.status in RUNNING)
    if running > bounds.batch:
        found.append(f"batch_exceeded: {running} running")
    return found


def stuck(state: State, variant: str, bounds: Bounds) -> bool:
    """Deadlock: a request is not terminal, yet the scheduler cannot move."""

    requests, _ = state
    if all(q.status in TERMINAL or q.status == "new" for q in requests):
        return False
    client = ("admit(", "cancel(")
    moves = (label for label, _ in successors(state, variant, bounds))
    return not any(not label.startswith(client) for label in moves)


def _problems(state: State, variant: str, bounds: Bounds) -> list[str]:
    found = violations(state, bounds)
    if not found and stuck(state, variant, bounds):
        found = [_DEADLOCK]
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
        broken = _problems(state, variant, bounds)
        if broken:
            trace = _trace(parents, state)
            return _report(
                variant, bounds, "violated", len(parents), transitions, broken, trace
            )
        for action, following in successors(state, variant, bounds):
            transitions += 1
            if following in parents:
                continue
            if len(parents) >= bounds.max_states:
                return _report(
                    variant, bounds, "incomplete", len(parents), transitions, [], None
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
    exploration = {"holds": "complete", "violated": "stopped at violation"}
    return {
        "schema": "metria.scheduler_model_check.v1",
        "model_version": MODEL_VERSION,
        "variant": variant,
        "bounds": {
            "requests": bounds.requests,
            "blocks": bounds.blocks,
            "batch": bounds.batch,
            "length": bounds.length,
            "max_states": bounds.max_states,
        },
        "status": status,
        "exploration": exploration.get(status, "state limit reached"),
        "states": states,
        "transitions": transitions,
        "violations": broken,
        "counterexample": trace,
        "fairness": "not checked: liveness requires weak fairness of the scheduler "
        "and eventual client and engine progress (stated assumption)",
    }


def replay(
    variant: str, bounds: Bounds, operations: list[str]
) -> tuple[str | None, list[str]]:
    """Replay labels; returns (reason it stopped, problems at the end)."""

    state = initial(bounds)
    for index, label in enumerate(operations):
        following = dict(successors(state, variant, bounds)).get(label)
        if following is None:
            return f"operation {index} ({label}) is not enabled", []
        state = following
    return None, _problems(state, variant, bounds)


_SPEC = (
    "Single-worker scheduler model version 1. In every reachable state: each "
    "request terminates at most once; no token follows an acknowledged cancel; "
    "every block is free or owned by exactly one running request that lists it; "
    "every produced token reaches its own request; batch and length bounds hold; "
    "and a non-terminal request can always progress without client action."
)


def documents(report: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    from .contracts import (
        canonical_json,
        obligation_digest,
        validate_obligation,
        validate_result,
    )

    bounds = report["bounds"]
    variant = report["variant"]
    duty = validate_obligation(
        {
            "schema": "metria.formal_obligation.v1",
            "obligation_id": f"scheduler.lifecycle-safety.{variant.replace('_', '-')}",
            "property_id": "scheduler.single_worker_safety",
            "property_version": MODEL_VERSION,
            "subject": {
                "scope": "model",
                "ref": f"metria.formal.scheduler_model ({variant})",
            },
            "spec_sha256": hashlib.sha256(_SPEC.encode()).hexdigest(),
            "assumptions": [
                {
                    "id": "single-worker",
                    "statement": "One scheduler; actions are atomic.",
                },
                {
                    "id": "safety-only",
                    "statement": "Liveness needs fairness assumptions and is not claimed.",
                },
                {
                    "id": "cache-linked",
                    "statement": "KV block reuse safety is #281's obligation.",
                },
            ],
            "domain": {
                "kind": "finite_state",
                "description": f"{bounds['requests']} requests, {bounds['blocks']} blocks, "
                f"batch {bounds['batch']}, length {bounds['length']}",
            },
        }
    )
    status = {"holds": "PROVED", "violated": "COUNTEREXAMPLE"}.get(
        report["status"], "UNKNOWN"
    )
    result: dict[str, Any] = {
        "schema": "metria.formal_result.v1",
        "obligation_id": duty["obligation_id"],
        "obligation_sha256": obligation_digest(duty),
        "status": status,
        "strength": "exhaustive" if status == "PROVED" else "none",
        "scope": "model",
        "backend": {"name": "metria-scheduler-model-bfs", "version": MODEL_VERSION},
        "trust": "trusted_solver",
        "evidence_sha256": hashlib.sha256(canonical_json(report).encode()).hexdigest(),
        "assumption_witness": {
            "status": "justified",
            "justification": "The initial state (nothing admitted, all blocks free) "
            "is reachable.",
        },
    }
    if status == "COUNTEREXAMPLE":
        result["counterexample_sha256"] = hashlib.sha256(
            canonical_json(report["counterexample"]).encode()
        ).hexdigest()
    return duty, validate_result(result)
