"""KV-transfer ownership between prefill and decode workers (#289, staged).

This is one narrow distributed protocol, not a claim about every NCCL or
GPU topology. A prefill worker computes a request's KV state and transfers
it to a decode worker. The decode worker commits the copy and acknowledges
it. The prefill worker frees its copy only after an acknowledgement for the
current epoch.

**Network.** Messages carry ``(request, epoch)``. The network may drop,
duplicate (at most ``copies`` in flight) and reorder them. The prefill
worker may resend a transfer whenever none is in flight (idempotent retry).

**Failures.**

* The coordinator may abort a request: its epoch is bumped, and both workers
  discard their state for it.
* A decode worker may crash: it loses its committed copy, and the
  coordinator bumps the epoch so that the prefill worker recomputes and
  resends.

Each request has at most ``max_epoch - 1`` failures.

**Safety**, in every reachable state:

* no premature free: a prefill copy is freed for the current epoch only
  after the decode worker committed that epoch;
* no duplicate commit of one ``(request, epoch)``;
* no stale commit: a committed copy always has the current epoch;
* no cross-request mix: a request's slot holds only its own KV.

**Conditional liveness**, checked rather than assumed: from every reachable
state, every request can still be consumed using only protocol steps (no
further drops, duplicates, crashes or aborts). This assumes fair delivery
and that failures eventually stop. It is not a claim that the protocol
terminates under arbitrary failures.

Faulty variants: ``free_on_send``, ``no_dedup``, ``stale_epoch_accepted``,
``ack_epoch_ignored``, ``request_id_ignored``, ``crash_without_epoch_bump`` and
``no_resend`` (a single transfer attempt, so one drop prevents progress).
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
    "free_on_send",
    "no_dedup",
    "stale_epoch_accepted",
    "ack_epoch_ignored",
    "request_id_ignored",
    "crash_without_epoch_bump",
    "no_resend",
)
ENVIRONMENT = ("drop(", "duplicate(", "abort(", "crash(")
_NO_PROGRESS = "no_progress: some request can never finish even if failures stop"


class Request(NamedTuple):
    epoch: int  # coordinator's current epoch
    prefill: str  # idle | holding | freed
    prefill_epoch: int
    decode: str  # waiting | committed | consumed
    decode_epoch: int  # epoch of the committed copy
    slot_owner: int  # request whose KV sits in this request's decode slot (-1 none)
    commits: tuple[int, ...]  # commit count per epoch
    sent: bool  # a transfer was sent in this epoch (only the no_resend bug reads it)


Message = tuple[str, int, int]  # (transfer | ack, request, epoch)
State = tuple[tuple[Request, ...], tuple[Message, ...]]


@dataclass(frozen=True)
class Bounds:
    requests: int = 2
    max_epoch: int = 2
    copies: int = 2
    max_states: int = 2_000_000

    def validate(self) -> None:
        if not 1 <= self.requests <= 3 or not 1 <= self.max_epoch <= 3:
            raise ValueError("bounds: 1-3 requests and 1-3 epochs")
        if not 1 <= self.copies <= 3 or self.max_states < 1:
            raise ValueError("bounds: 1-3 message copies and a positive state limit")


def initial(bounds: Bounds) -> State:
    zero = (0,) * bounds.max_epoch
    request = Request(0, "idle", 0, "waiting", -1, -1, zero, False)
    return (request,) * bounds.requests, ()


def _set(items: tuple[Any, ...], index: int, value: Any) -> tuple[Any, ...]:
    return items[:index] + (value,) + items[index + 1 :]


def _add(
    messages: tuple[Message, ...], message: Message, copies: int
) -> tuple[Message, ...]:
    """Put a message in flight; beyond ``copies`` identical ones the network drops it."""

    if messages.count(message) >= copies:
        return messages
    return tuple(sorted(messages + (message,)))


def _label(message: Message) -> str:
    kind, r, epoch = message
    return f"{kind},r{r},e{epoch}"


def successors(
    state: State, variant: str, bounds: Bounds
) -> Iterator[tuple[str, State]]:
    requests, messages = state
    for r, req in enumerate(requests):
        yield from _prefill(state, r, req, variant, bounds)
        if req.decode == "committed" and req.prefill == "freed":
            consumed = req._replace(decode="consumed")
            yield f"consume(r{r})", (_set(requests, r, consumed), messages)
        if req.decode != "consumed" and req.epoch + 1 < bounds.max_epoch:
            yield from _failures(state, r, req, variant)
    for index, message in enumerate(messages):
        if index and messages[index - 1] == message:
            continue  # identical copies behave identically
        yield from _deliver(state, index, message, variant, bounds)
        rest = messages[:index] + messages[index + 1 :]
        yield f"drop({_label(message)})", (requests, rest)
        if messages.count(message) < bounds.copies:
            duplicated = _add(messages, message, bounds.copies)
            yield f"duplicate({_label(message)})", (requests, duplicated)


def _prefill(
    state: State, r: int, req: Request, variant: str, bounds: Bounds
) -> Iterator[tuple[str, State]]:
    requests, messages = state
    if req.prefill == "idle":
        holding = req._replace(prefill="holding", prefill_epoch=req.epoch)
        yield f"compute(r{r})", (_set(requests, r, holding), messages)
    transfer = ("transfer", r, req.prefill_epoch)
    retry_blocked = variant == "no_resend" and req.sent  # BUG: a single attempt only
    if req.prefill == "holding" and transfer not in messages and not retry_blocked:
        after = req._replace(sent=True)
        if variant == "free_on_send":
            after = after._replace(prefill="freed")
        label = f"send(r{r},e{req.prefill_epoch})"
        sent = _add(messages, transfer, bounds.copies)
        yield label, (_set(requests, r, after), sent)


def _failures(
    state: State, r: int, req: Request, variant: str
) -> Iterator[tuple[str, State]]:
    requests, messages = state
    bumped = req._replace(
        epoch=req.epoch + 1,
        prefill="idle",
        decode="waiting",
        decode_epoch=-1,
        slot_owner=-1,
        sent=False,
    )
    yield f"abort(r{r})", (_set(requests, r, bumped), messages)
    if req.decode != "committed":
        return
    if variant == "crash_without_epoch_bump":
        # BUG: the crash goes unnoticed, so nothing is recomputed.
        lost = req._replace(decode="waiting", decode_epoch=-1, slot_owner=-1)
        yield f"crash(r{r})", (_set(requests, r, lost), messages)
        return
    # The coordinator detects the crash and bumps the epoch; a prefill copy
    # still held is re-tagged for the new epoch, a freed one is recomputed.
    if req.prefill == "holding":
        recovered = bumped._replace(prefill="holding", prefill_epoch=bumped.epoch)
    else:
        recovered = bumped
    yield f"crash(r{r})", (_set(requests, r, recovered), messages)


def _ack(
    requests: tuple[Request, ...], source: int, epoch: int, variant: str
) -> tuple[Request, ...]:
    req = requests[source]
    current = epoch == req.prefill_epoch == req.epoch
    if req.prefill == "holding" and (current or variant == "ack_epoch_ignored"):
        return _set(requests, source, req._replace(prefill="freed"))
    return requests


def _deliver(
    state: State, index: int, message: Message, variant: str, bounds: Bounds
) -> Iterator[tuple[str, State]]:
    requests, messages = state
    kind, source, epoch = message
    rest = messages[:index] + messages[index + 1 :]
    label = f"deliver({_label(message)})"
    if kind == "ack":
        yield label, (_ack(requests, source, epoch, variant), rest)
        return
    target = source
    if variant == "request_id_ignored":
        waiting = [i for i, q in enumerate(requests) if q.decode == "waiting"]
        target = waiting[0] if waiting else source
    req = requests[target]
    accept = epoch == req.epoch or variant == "stale_epoch_accepted"
    duplicate = req.decode == "committed" and req.decode_epoch == epoch
    if accept and (req.decode == "waiting" or (duplicate and variant == "no_dedup")):
        commits = _set(req.commits, epoch, req.commits[epoch] + 1)
        committed = req._replace(
            decode="committed", decode_epoch=epoch, slot_owner=source, commits=commits
        )
        acked = _add(rest, ("ack", source, epoch), bounds.copies)
        yield label, (_set(requests, target, committed), acked)
    elif accept and duplicate:
        reacked = _add(rest, ("ack", source, epoch), bounds.copies)
        yield label, (requests, reacked)  # re-acknowledge
    else:
        yield label, (requests, rest)  # stale or unexpected: dropped


def violations(state: State) -> list[str]:
    requests, _ = state
    found = []
    for r, req in enumerate(requests):
        if any(count > 1 for count in req.commits):
            found.append(
                f"duplicate_commit: r{r} commits per epoch {list(req.commits)}"
            )
        if req.decode == "committed" and req.decode_epoch != req.epoch:
            found.append(
                f"stale_commit: r{r} holds epoch {req.decode_epoch}, current {req.epoch}"
            )
        if req.decode in ("committed", "consumed") and req.slot_owner != r:
            found.append(f"cross_request_mix: r{r}'s slot holds r{req.slot_owner}'s KV")
        current_freed = req.prefill == "freed" and req.prefill_epoch == req.epoch
        if current_freed and req.decode == "waiting":
            found.append(
                f"premature_free: r{r} freed epoch {req.epoch} before a commit"
            )
    return found


def _goal(state: State) -> bool:
    return all(req.decode == "consumed" for req in state[0])


def check(variant: str = "correct", bounds: Bounds | None = None) -> dict[str, Any]:
    """Safety by BFS (minimal traces), then conditional liveness on the graph."""

    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {', '.join(VARIANTS)}")
    bounds = bounds or Bounds()
    bounds.validate()
    root = initial(bounds)
    parents: dict[State, tuple[State | None, str]] = {root: (None, "init")}
    protocol: dict[State, list[State]] = {}
    queue = deque([root])
    transitions = 0
    while queue:
        state = queue.popleft()
        broken = violations(state)
        if broken:
            trace = _trace(parents, state)
            return _report(
                variant, bounds, "violated", len(parents), transitions, broken, trace
            )
        protocol[state] = []
        for action, following in successors(state, variant, bounds):
            transitions += 1
            if not action.startswith(ENVIRONMENT):
                protocol[state].append(following)
            if following in parents:
                continue
            if len(parents) >= bounds.max_states:
                return _report(
                    variant, bounds, "incomplete", len(parents), transitions, [], None
                )
            parents[following] = (state, action)
            queue.append(following)
    stuck = _no_progress(protocol, parents)
    if stuck is not None:
        trace = _trace(parents, stuck)
        report = _report(
            variant,
            bounds,
            "violated",
            len(parents),
            transitions,
            [_NO_PROGRESS],
            trace,
        )
        report["exploration"] = "complete; conditional liveness violated"
        return report
    return _report(variant, bounds, "holds", len(parents), transitions, [], None)


def _no_progress(
    edges: dict[State, list[State]], parents: dict[State, tuple[State | None, str]]
) -> State | None:
    """The shallowest reachable state from which protocol steps cannot finish."""

    reverse: dict[State, list[State]] = {}
    for state, targets in edges.items():
        for target in targets:
            reverse.setdefault(target, []).append(state)
    good = {state for state in edges if _goal(state)}
    frontier = deque(good)
    while frontier:
        for previous in reverse.get(frontier.popleft(), ()):
            if previous not in good:
                good.add(previous)
                frontier.append(previous)
    order = {state: i for i, state in enumerate(parents)}  # BFS discovery order
    bad = [state for state in edges if state not in good]
    return min(bad, key=order.__getitem__) if bad else None


def _trace(parents: dict[State, tuple[State | None, str]], state: State) -> list[str]:
    actions = []
    current: State | None = state
    while current is not None:
        previous, action = parents[current]
        actions.append(action)
        current = previous
    return list(reversed(actions))


ASSUMPTIONS = {
    "failure_model": "drop, duplicate (bounded copies) and reorder messages; coordinator "
    "aborts; decode crashes detected by the coordinator; at most max_epoch - 1 failures "
    "per request",
    "fairness": "conditional liveness: progress must remain possible once failures stop",
    "topology": "one prefill and one decode worker; no tensor or pipeline parallel ranks",
}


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
        "schema": "metria.distributed_model_check.v1",
        "model_version": MODEL_VERSION,
        "variant": variant,
        "bounds": {
            "requests": bounds.requests,
            "max_epoch": bounds.max_epoch,
            "copies": bounds.copies,
            "max_states": bounds.max_states,
        },
        "status": status,
        "exploration": exploration.get(status, "state limit reached"),
        "states": states,
        "transitions": transitions,
        "violations": broken,
        "counterexample": trace,
        "assumptions": dict(ASSUMPTIONS),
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
    found = violations(state)
    if not found and not any(_goal(s) for s in _closure(state, variant, bounds)):
        found = [_NO_PROGRESS]
    return None, found


def _closure(state: State, variant: str, bounds: Bounds) -> set[State]:
    seen = {state}
    queue = deque([state])
    while queue:
        for action, following in successors(queue.popleft(), variant, bounds):
            if not action.startswith(ENVIRONMENT) and following not in seen:
                seen.add(following)
                queue.append(following)
    return seen


_SPEC = (
    "KV-transfer ownership protocol version 1 between one prefill and one decode "
    "worker over a dropping, duplicating, reordering network with epochs, "
    "acknowledgements, idempotent resend, coordinator aborts and detected decode "
    "crashes. Safety: no premature free, no duplicate commit, no stale commit, no "
    "cross-request mix. Conditional liveness: every request can finish once failures stop."
)


def documents(report: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    from .contracts import (
        canonical_json,
        obligation_digest,
        validate_obligation,
        validate_result,
    )

    variant = report["variant"]
    bounds = report["bounds"]
    duty = validate_obligation(
        {
            "schema": "metria.formal_obligation.v1",
            "obligation_id": f"distributed.kv-transfer.{variant.replace('_', '-')}",
            "property_id": "distributed.kv_transfer_ownership",
            "property_version": MODEL_VERSION,
            "subject": {
                "scope": "model",
                "ref": f"metria.formal.distributed_model ({variant})",
            },
            "spec_sha256": hashlib.sha256(_SPEC.encode()).hexdigest(),
            "assumptions": [
                {"id": key.replace("_", "-"), "statement": value}
                for key, value in report["assumptions"].items()
            ],
            "domain": {
                "kind": "finite_state",
                "description": f"{bounds['requests']} requests, epochs below "
                f"{bounds['max_epoch']}, at most {bounds['copies']} copies in flight",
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
        "backend": {"name": "metria-distributed-model-bfs", "version": MODEL_VERSION},
        "trust": "trusted_solver",
        "evidence_sha256": hashlib.sha256(canonical_json(report).encode()).hexdigest(),
        "assumption_witness": {
            "status": "justified",
            "justification": "The failure-free run that transfers and consumes every "
            "request is reachable.",
        },
    }
    if status == "COUNTEREXAMPLE":
        result["counterexample_sha256"] = hashlib.sha256(
            canonical_json(report["counterexample"]).encode()
        ).hexdigest()
    return duty, validate_result(result)
