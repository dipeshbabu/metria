"""Instrumented CPU reference allocator for KV-cache trace qualification (#282).

A small paged, prefix-caching block allocator with LRU eviction, driven by a
seeded workload. It records every transition at its linearization point in
the ``metria.kv_cache_trace.v1`` format (profile ``metria-reference-v1``),
together with the reference count and generation after the event. It
exists to qualify the trace checker end to end on a CPU: injected lifecycle
faults must be detected, and event loss must make a trace incomplete.

It is not a model of any particular engine; the vLLM mapping is documented
separately and stays staged until an adapter is qualified on engine traces.
"""

from __future__ import annotations

import random
import time
from typing import Any

from .kv_trace import TRACE_SCHEMA

FAULTS = (
    "none",
    "skip_ref_increment",  # a prefix hit does not take a reference
    "evict_referenced",  # eviction ignores reference counts
    "release_during_read",  # release does not wait for an in-flight read
    "ignore_namespace",  # the prefix index ignores the compatibility namespace
    "reuse_generation",  # reallocation keeps the old generation
)
NAMESPACES = ("base", "lora-a")
VERSION = "1"


class Recorder:
    """Collects events with sequence numbers; can drop every n-th event."""

    def __init__(self, drop_every: int = 0, enabled: bool = True) -> None:
        self.events: list[dict[str, Any]] = []
        self.seq = 0
        self.dropped = 0
        self.drop_every = drop_every
        self.enabled = enabled

    def __call__(self, op: str, **fields: Any) -> None:
        if not self.enabled:
            return
        self.seq += 1
        if self.drop_every and self.seq % self.drop_every == 0:
            self.dropped += 1
            return
        self.events.append({"seq": self.seq - 1, "op": op, **fields})


class ReferenceCache:
    def __init__(self, blocks: int, fault: str, record: Recorder) -> None:
        if fault not in FAULTS:
            raise ValueError(f"fault must be one of {', '.join(FAULTS)}")
        self.fault, self.record = fault, record
        self.free = [f"blk-{i}" for i in range(blocks)]
        self.refcount: dict[str, int] = {}
        self.pins: dict[str, int] = {}
        self.generation: dict[str, int] = {b: 0 for b in self.free}
        self.index: dict[Any, str] = {}  # prefix key -> sealed block
        self.key_of: dict[str, Any] = {}
        self.lru: list[str] = []  # sealed blocks, least recently used first
        self.held: dict[str, list[str]] = {}
        self.namespace: dict[str, str] = {}
        self.reading: dict[str, str] = {}

    def _key(self, rid: str, prefix: str) -> Any:
        if self.fault == "ignore_namespace":
            return prefix
        return (self.namespace[rid], prefix)

    def _touch(self, block: str) -> None:
        if block in self.lru:
            self.lru.remove(block)
        self.lru.append(block)

    def start(self, rid: str, namespace: str) -> None:
        self.namespace[rid] = namespace
        self.held[rid] = []
        self.record("start", request=rid, namespace=namespace)

    def grow(self, rid: str, prefix: str) -> bool:
        """Extend a request by one block: a prefix hit or allocate and append."""

        key = self._key(rid, prefix)
        block = self.index.get(key)
        if block is not None and block not in self.held[rid]:
            self.refcount[block] += 0 if self.fault == "skip_ref_increment" else 1
            self.held[rid].append(block)
            self._touch(block)
            self.record(
                "hit",
                request=rid,
                block=block,
                prefix=prefix,
                refcount=self.refcount[block],
                generation=self.generation[block],
            )
            return True
        if not self.free and not self.evict_one():
            return False
        block = self.free.pop(0)
        self.generation[block] += 0 if self.fault == "reuse_generation" else 1
        self.refcount[block], self.pins[block] = 1, 0
        self.held[rid].append(block)
        self.record(
            "allocate",
            request=rid,
            block=block,
            refcount=1,
            generation=self.generation[block],
        )
        self.index[key], self.key_of[block] = block, key
        self._touch(block)
        self.record("append", request=rid, block=block, prefix=prefix, refcount=1)
        return True

    def _evictable(self, block: str) -> bool:
        unreferenced = self.refcount[block] == 0 or self.fault == "evict_referenced"
        return block in self.lru and unreferenced and self.pins[block] == 0

    def evict_block(self, block: str) -> bool:
        """Evict one named block if the eviction policy allows it."""

        if not self._evictable(block):
            return False
        self.lru.remove(block)
        del self.index[self.key_of.pop(block)]
        self.free.append(block)
        self.record("evict", block=block, generation=self.generation[block])
        return True

    def evict_one(self) -> bool:
        for block in self.lru:
            if self._evictable(block):
                return self.evict_block(block)
        return False

    def begin_read(self, rid: str) -> None:
        block = self.held[rid][-1]
        self.pins[block] += 1
        self.reading[rid] = block
        self.record(
            "begin_read", request=rid, block=block, generation=self.generation[block]
        )

    def end_read(self, rid: str) -> None:
        block = self.reading.pop(rid)
        self.pins[block] -= 1
        self.record("end_read", request=rid, block=block)

    def release(self, rid: str, op: str) -> None:
        if rid in self.reading and self.fault != "release_during_read":
            self.end_read(rid)  # correct: wait for the in-flight read
        for block in self.held.pop(rid):
            self.refcount[block] -= 1
        self.record(op, request=rid)
        if rid in self.reading:
            self.end_read(rid)  # faulty: the read finishes after release


def _prefixes(tokens: str) -> list[str]:
    return ["/".join(tokens[: i + 1]) for i in range(len(tokens))]


def _step(
    rng: random.Random, cache: ReferenceCache, active: dict[str, dict[str, Any]]
) -> None:
    rid = rng.choice(sorted(active))
    row = active[rid]
    roll = rng.random()
    if rid in cache.reading:
        if roll < 0.15:
            cache.release(rid, "cancel")
            del active[rid]
        else:
            cache.end_read(rid)
    elif row["pos"] < len(row["prefixes"]) and roll < 0.7:
        if cache.grow(rid, row["prefixes"][row["pos"]]):
            row["pos"] += 1
        else:
            cache.release(rid, "preempt")
            row["pos"], row["preempted"] = 0, True
    elif cache.held.get(rid) and roll < 0.85:
        cache.begin_read(rid)
    elif row["pos"] == len(row["prefixes"]):
        cache.release(rid, "complete")
        del active[rid]
    elif roll > 0.97:
        cache.release(rid, "cancel")
        del active[rid]


def run_workload(
    seed: int = 0,
    steps: int = 300,
    blocks: int = 6,
    fault: str = "none",
    drop_every: int = 0,
    record: bool = True,
) -> dict[str, Any]:
    """Run a seeded workload and return its trace (deterministic per argument)."""

    if steps < 1 or not 1 <= blocks <= 4096 or drop_every < 0:
        raise ValueError("steps >= 1, 1-4096 blocks and drop_every >= 0")
    rng = random.Random(seed)
    recorder = Recorder(drop_every, enabled=record)
    cache = ReferenceCache(blocks, fault, recorder)
    active: dict[str, dict[str, Any]] = {}
    started = 0
    for _ in range(steps):
        restart = [r for r, row in sorted(active.items()) if row.get("preempted")]
        if restart:
            active[restart[0]]["preempted"] = False
            cache.start(restart[0], active[restart[0]]["namespace"])
        elif not active or (len(active) < 4 and rng.random() < 0.25):
            rid, started = f"req-{started}", started + 1
            namespace = rng.choice(NAMESPACES)
            tokens = "".join(rng.choice("ab") for _ in range(rng.randint(1, 4)))
            active[rid] = {
                "namespace": namespace,
                "prefixes": _prefixes(tokens),
                "pos": 0,
            }
            cache.start(rid, namespace)
        else:
            _step(rng, cache, active)
    for rid in sorted(active):  # drain: every request finishes
        if active[rid].get("preempted"):
            cache.start(rid, active[rid]["namespace"])
        cache.release(rid, "cancel")
    return {
        "schema": TRACE_SCHEMA,
        "runtime": {
            "engine": "metria-reference-allocator",
            "version": VERSION,
            "profile": "metria-reference-v1",
            "instrumentation": f"recorder-v{VERSION}",
        },
        "capture": {
            "complete": recorder.dropped == 0,
            "dropped_events": recorder.dropped,
        },
        "events": recorder.events,
    }


def measure_overhead(
    seed: int = 0, steps: int = 2000, repeats: int = 5
) -> dict[str, Any]:
    """Wall-clock cost of recording, from paired runs with recording on and off."""

    def best(record: bool) -> float:
        times = []
        for _ in range(repeats):
            begin = time.perf_counter()
            run_workload(seed, steps, record=record)
            times.append(time.perf_counter() - begin)
        return min(times)

    events = len(run_workload(seed, steps)["events"])
    on, off = best(True), best(False)
    return {
        "events": events,
        "recorded_s": on,
        "unrecorded_s": off,
        "overhead_ratio": on / off if off else None,
        "ns_per_event": max(on - off, 0.0) / events * 1e9 if events else None,
    }
