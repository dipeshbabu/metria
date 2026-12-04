"""Declared arrival schedules for endpoint verification (#246 step 2, staged).

With an ``arrival`` block, after the sequential trials, both deployments
receive the same planned request schedule:

* ``recorded``: relative arrival offsets from an approved log
  (``offsets_seconds``), applied to the workload prompts in order;
* ``uniform``: ``requests`` arrivals at a fixed ``rate_per_second``;
* ``poisson``: ``requests`` arrivals with exponential gaps at
  ``rate_per_second``, drawn from a fixed ``seed``.

Prompts are reused in workload order when the schedule is longer than the
workload. At most ``max_in_flight`` requests are outstanding; an arrival that
finds no free slot waits, and that wait is recorded. The dispatcher compares
each actual submission with its planned offset. Lateness beyond
``tolerance_seconds`` is a **deviation**: it is exposed in the evidence, and
a run whose schedule was not preserved becomes an evidence gap. Unequal load
then never looks like a fair comparison.

Requests carry token-ID prompts only and never execute tools. The times are
client wall-clock times and include the network.
"""

from __future__ import annotations

import math
import random
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from types import MappingProxyType
from typing import Any

from ..models import MetricDefinition, MetricDirection, MetricSummary, RunRecord
from ..protocols import InferenceRequest, MeasurementResult

ARRIVAL_KEY = "arrival"
NAME = "metria.arrival_schedule"
VERSION = "1"
SCHEMA = "metria.arrival_schedule.v1"
COMPARISON_SCHEMA = "metria.arrival_schedule_comparison.v1"
EVIDENCE_KEY = "arrival_schedule"
PROFILES = ("recorded", "uniform", "poisson")
MAX_REQUESTS = 10_000
MIN_SAMPLES = MappingProxyType({50: 10, 95: 20})
DEFINITIONS = MappingProxyType(
    {
        **{
            f"e2e_p{q}_ratio": MetricDefinition(
                f"e2e_p{q}_ratio",
                "ratio",
                MetricDirection.LOWER_IS_BETTER,
                NAME,
                VERSION,
            )
            for q in MIN_SAMPLES
        },
        "candidate_error_rate": MetricDefinition(
            "candidate_error_rate",
            "fraction",
            MetricDirection.LOWER_IS_BETTER,
            NAME,
            VERSION,
        ),
    }
)


def _number(value: Any, label: str, *, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"arrival.{label} must be a number")
    number = float(value)
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError(f"arrival.{label} must be between {low:g} and {high:g}")
    return number


def _integer(value: Any, label: str, *, low: int, high: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not low <= value <= high
    ):
        raise ValueError(f"arrival.{label} must be an integer from {low} to {high}")
    return value


def arrival_settings(config: Mapping[str, Any]) -> dict[str, Any] | None:
    """Validate the optional ``arrival`` block of an endpoint workload."""

    value = config.get(ARRIVAL_KEY)
    if value is None:
        return None
    if not isinstance(value, Mapping) or value.get("profile") not in PROFILES:
        raise ValueError(f"arrival.profile must be one of {', '.join(PROFILES)}")
    profile = value["profile"]
    common = {"profile", "max_in_flight", "tolerance_seconds"}
    allowed = common | (
        {"offsets_seconds"}
        if profile == "recorded"
        else {"rate_per_second", "requests", "seed"}
    )
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(
            f"arrival ({profile}) does not accept {', '.join(sorted(unknown))}"
        )
    settings: dict[str, Any] = {
        "profile": profile,
        "max_in_flight": _integer(
            value.get("max_in_flight", 8), "max_in_flight", low=1, high=256
        ),
        "tolerance_seconds": _number(
            value.get("tolerance_seconds", 0.05),
            "tolerance_seconds",
            low=0.001,
            high=60,
        ),
    }
    if profile == "recorded":
        offsets = value.get("offsets_seconds")
        if not isinstance(offsets, Sequence) or isinstance(offsets, str) or not offsets:
            raise ValueError("arrival.offsets_seconds must be a non-empty list")
        if len(offsets) > MAX_REQUESTS:
            raise ValueError(
                f"arrival.offsets_seconds allows at most {MAX_REQUESTS} entries"
            )
        numbers = [_number(o, "offsets_seconds", low=0, high=86_400) for o in offsets]
        if any(b < a for a, b in zip(numbers, numbers[1:], strict=False)):
            raise ValueError("arrival.offsets_seconds must be non-decreasing")
        settings["offsets_seconds"] = tuple(numbers)  # immutable, like recipe specs
        return settings
    settings["rate_per_second"] = _number(
        value.get("rate_per_second"), "rate_per_second", low=0.001, high=1000
    )
    settings["requests"] = _integer(
        value.get("requests"), "requests", low=1, high=MAX_REQUESTS
    )
    if profile == "poisson":
        settings["seed"] = _integer(value.get("seed", 0), "seed", low=0, high=2**31 - 1)
    elif "seed" in value:
        raise ValueError("arrival.seed applies only to the poisson profile")
    return settings


def plan(settings: Mapping[str, Any]) -> list[float]:
    """Planned offsets in seconds from the start of the schedule (deterministic)."""

    if settings["profile"] == "recorded":
        return list(settings["offsets_seconds"])
    rate, count = settings["rate_per_second"], settings["requests"]
    if settings["profile"] == "uniform":
        return [index / rate for index in range(count)]
    generator = random.Random(settings["seed"])
    offsets, now = [], 0.0
    for _ in range(count):
        offsets.append(now)
        now += generator.expovariate(rate)
    return offsets


def replay(
    session: Any,
    rows: Sequence[Mapping[str, Any]],
    settings: Mapping[str, Any],
    *,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Dispatch the planned schedule and return bounded evidence."""

    infer = getattr(session, "infer_timed", None)
    if infer is None:
        raise RuntimeError("this runtime session cannot replay an arrival schedule")
    if not rows:
        raise ValueError("an arrival schedule needs at least one workload prompt")
    offsets = plan(settings)
    slots = threading.BoundedSemaphore(settings["max_in_flight"])
    results: list[dict[str, Any] | None] = [None] * len(offsets)

    def send(
        index: int,
        row: Mapping[str, Any],
        planned: float,
        dispatched: float,
        waited: float,
    ) -> None:
        try:
            _, timing = infer(
                InferenceRequest(prompt=row["prompt"], generation=row["generation"])
            )
            outcome = {"ok": True, "seconds": timing["seconds"]}
        except Exception as error:  # the request failed; the schedule continues
            outcome = {"ok": False, "error": type(error).__name__}
        finally:
            slots.release()
        results[index] = {
            "id": row["id"],
            "planned_offset_seconds": planned,
            "dispatched_offset_seconds": dispatched,
            "lateness_seconds": dispatched - planned,
            "capacity_wait_seconds": waited,
            **outcome,
        }

    start = clock()
    with ThreadPoolExecutor(max_workers=settings["max_in_flight"]) as pool:
        for index, planned in enumerate(offsets):
            remaining = start + planned - clock()
            if remaining > 0:
                sleep(remaining)
            before = clock()
            slots.acquire()
            waited = clock() - before
            dispatched = clock() - start
            pool.submit(
                send, index, rows[index % len(rows)], planned, dispatched, waited
            )
    retained = [row for row in results if row is not None]
    return {
        "schema": SCHEMA,
        "method": NAME,
        "method_version": VERSION,
        "boundary": "client monotonic clock; includes the network and capacity waits",
        "settings": dict(settings),
        "requests": retained,
        "summary": summarize(retained, settings),
    }


def _percentile(values: Sequence[float], q: int) -> float | None:
    if len(values) < MIN_SAMPLES[q]:
        return None
    ordered = sorted(values)
    position = q / 100 * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize(
    rows: Sequence[Mapping[str, Any]], settings: Mapping[str, Any]
) -> dict[str, Any]:
    lateness = [row["lateness_seconds"] for row in rows]
    late = sum(value > settings["tolerance_seconds"] for value in lateness)
    seconds = [row["seconds"] for row in rows if row.get("ok")]
    errors = sum(not row.get("ok") for row in rows)
    return {
        "requests": len(rows),
        "errors": errors,
        "error_rate": errors / len(rows) if rows else None,
        "late_requests": late,
        "max_lateness_seconds": max(lateness, default=0.0),
        "capacity_waits": sum(row["capacity_wait_seconds"] > 0.001 for row in rows),
        "schedule_preserved": late == 0 and len(rows) == len(plan(settings)),
        **{f"e2e_p{q}_seconds": _percentile(seconds, q) for q in MIN_SAMPLES},
    }


def gaps(
    retained: Any, settings: Mapping[str, Any], observed: Sequence[Any]
) -> list[str]:
    """Evidence gaps for one run: missing evidence or an unpreserved schedule."""

    requests = retained.get("requests") if isinstance(retained, Mapping) else None
    if not isinstance(requests, Sequence) or isinstance(requests, str):
        return ["declared arrival schedule evidence is missing or incomplete"]
    if _canonical(retained.get("settings") or {}) != _canonical(settings):
        return ["arrival schedule evidence does not match the declared schedule"]
    expected = len(plan(settings))
    if len(requests) != expected or len(observed) != sum(
        bool(row.get("ok")) for row in requests
    ):
        return ["arrival schedule evidence is incomplete"]
    late = retained["summary"]["late_requests"]
    if late:
        return [
            f"the declared arrival schedule was not preserved: {late} of {expected} "
            f"requests were later than {settings['tolerance_seconds']:g} s"
        ]
    return []


def _canonical(settings: Mapping[str, Any]) -> Any:
    """Settings as plain JSON values, so tuples and lists compare equal."""

    import json

    return json.loads(json.dumps(dict(settings), sort_keys=True))


def _ratio(candidate: Any, reference: Any) -> float | None:
    if not isinstance(candidate, (int, float)) or not isinstance(
        reference, (int, float)
    ):
        return None
    return candidate / reference if reference > 0 else None


class ArrivalScheduleAnalysis:
    """Compare latency and errors under the same declared arrival schedule."""

    name = NAME
    version = VERSION

    def analyze(self, left: RunRecord, right: RunRecord) -> MeasurementResult:
        reference, candidate = _evidence(left), _evidence(right)
        if _canonical(reference["settings"]) != _canonical(candidate["settings"]):
            raise ValueError("reference and candidate used different arrival schedules")
        ref, cand = reference["summary"], candidate["summary"]
        values = {
            **{
                f"e2e_p{q}_ratio": _ratio(
                    cand[f"e2e_p{q}_seconds"], ref[f"e2e_p{q}_seconds"]
                )
                for q in MIN_SAMPLES
            },
            "candidate_error_rate": cand["error_rate"],
        }
        present = {name: value for name, value in values.items() if value is not None}
        metrics = {
            name: MetricSummary(
                definition=DEFINITIONS[name],
                value=value,
                aggregation="derived",
                coverage=1.0,
            )
            for name, value in present.items()
        }
        return MeasurementResult(
            metrics=metrics,
            evidence={
                "schema": COMPARISON_SCHEMA,
                "method": NAME,
                "method_version": VERSION,
                "settings": dict(reference["settings"]),
                "reference": dict(ref),
                "candidate": dict(cand),
                "unavailable": sorted(set(DEFINITIONS) - set(present)),
            },
        )


def _evidence(record: RunRecord) -> Mapping[str, Any]:
    measurements = record.evidence.get("measurements")
    capture = (
        measurements.get("kv_fidelity.decode_time_trajectory")
        if isinstance(measurements, Mapping)
        else None
    )
    value = capture.get(EVIDENCE_KEY) if isinstance(capture, Mapping) else None
    if not isinstance(value, Mapping) or value.get("schema") != SCHEMA:
        raise ValueError(f"run {record.run_id!r} has no arrival schedule evidence")
    return value
