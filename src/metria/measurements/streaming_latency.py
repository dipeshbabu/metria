"""Streaming latency and reliability for endpoint verification (staged).

With a ``streaming`` block, after the sequential trials (and before any
concurrent pass) every prompt is streamed once per round, one request at a
time, prompts interleaved round by round. Both runs use the same schedule.

Per request the client records, on its monotonic clock from submission:

* time to the first output event (TTFT) and to ``[DONE]`` (end-to-end);
* time per output token, ``(end - first) / (tokens - 1)``, only when the server
  returned native ``token_ids`` (never inferred from event counts, because
  servers coalesce tokens into events);
* errors by type (HTTP status, transport, deadline, malformed, oversized,
  partial stream) and whether streamed tokens equal the sequential output.

Percentiles use linear interpolation between order statistics and are
withheld below a minimum sample count (P50: 10, P95: 20, P99: 100). Goodput is
the fraction of all requests that succeeded within the declared SLOs. All times
include the network and any other traffic on the server; they compare two
deployments under the same client conditions, not native worker timing.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

from ..models import MetricDefinition, MetricDirection, MetricSummary, RunRecord
from ..protocols import InferenceRequest, MeasurementResult

STREAMING_KEY = "streaming"
NAME = "metria.streaming_latency"
VERSION = "1"
SCHEMA = "metria.streaming_latency.v1"
COMPARISON_SCHEMA = "metria.streaming_latency_comparison.v1"
EVIDENCE_KEY = "streaming_latency"
BOUNDARY = "client monotonic clock from request submission; includes the network"
MIN_SAMPLES = MappingProxyType({50: 10, 95: 20, 99: 100})
SERIES = ("ttft", "e2e", "tpot")
_PERCENTILE_METRICS = tuple(
    f"{series}_p{q}_ratio" for series in SERIES for q in MIN_SAMPLES
)
DEFINITIONS = MappingProxyType(
    {
        **{
            name: MetricDefinition(
                name, "ratio", MetricDirection.LOWER_IS_BETTER, NAME, VERSION
            )
            for name in _PERCENTILE_METRICS
        },
        "candidate_error_rate": MetricDefinition(
            "candidate_error_rate",
            "fraction",
            MetricDirection.LOWER_IS_BETTER,
            NAME,
            VERSION,
        ),
        "error_rate_delta": MetricDefinition(
            "error_rate_delta",
            "fraction_delta",
            MetricDirection.LOWER_IS_BETTER,
            NAME,
            VERSION,
        ),
        "candidate_goodput": MetricDefinition(
            "candidate_goodput",
            "fraction",
            MetricDirection.HIGHER_IS_BETTER,
            NAME,
            VERSION,
        ),
        "goodput_delta": MetricDefinition(
            "goodput_delta",
            "fraction_delta",
            MetricDirection.HIGHER_IS_BETTER,
            NAME,
            VERSION,
        ),
        "candidate_stream_agreement": MetricDefinition(
            "candidate_stream_agreement",
            "fraction",
            MetricDirection.HIGHER_IS_BETTER,
            NAME,
            VERSION,
        ),
    }
)


def _positive(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 < value <= 3600
    ):
        raise ValueError(f"streaming.{label} must be a positive number of seconds")
    return float(value)


def streaming_settings(config: Mapping[str, Any]) -> dict[str, Any] | None:
    """Validate the optional ``streaming`` block of an endpoint workload."""

    value = config.get(STREAMING_KEY)
    if value is None:
        return None
    allowed = {"rounds", "slo_ttft_seconds", "slo_e2e_seconds"}
    if not isinstance(value, Mapping) or set(value) - allowed:
        raise ValueError(
            "streaming accepts only rounds, slo_ttft_seconds and slo_e2e_seconds"
        )
    rounds = value.get("rounds", 3)
    if (
        isinstance(rounds, bool)
        or not isinstance(rounds, int)
        or not 1 <= rounds <= 200
    ):
        raise ValueError("streaming.rounds must be an integer from 1 to 200")
    result: dict[str, Any] = {"rounds": rounds}
    for key in ("slo_ttft_seconds", "slo_e2e_seconds"):
        if key in value:
            result[key] = _positive(value[key], key)
    return result


def percentile(values: Sequence[float], q: int) -> float | None:
    """Linear-interpolation percentile, or None below the minimum sample count."""

    if len(values) < MIN_SAMPLES[q]:
        return None
    ordered = sorted(values)
    position = q / 100 * (len(ordered) - 1)
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _series(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[float]]:
    series: dict[str, list[float]] = {name: [] for name in SERIES}
    for row in rows:
        if not row["ok"]:
            continue
        first, end = row["first_event_seconds"], row["end_seconds"]
        if first is not None:
            series["ttft"].append(first)
        if end is not None:
            series["e2e"].append(end)
        tokens = row["completion_tokens"]
        if first is not None and end is not None and tokens is not None and tokens >= 2:
            series["tpot"].append((end - first) / (tokens - 1))
    return series


def _good(row: Mapping[str, Any], settings: Mapping[str, Any]) -> bool:
    if not row["ok"] or row["first_event_seconds"] is None:
        return False
    ttft, e2e = settings.get("slo_ttft_seconds"), settings.get("slo_e2e_seconds")
    return (ttft is None or row["first_event_seconds"] <= ttft) and (
        e2e is None or row["end_seconds"] <= e2e
    )


def summarize(
    rows: Sequence[Mapping[str, Any]], settings: Mapping[str, Any]
) -> dict[str, Any]:
    """Distributions, error rates and goodput for one run's streamed requests."""

    series = _series(rows)
    errors = Counter(row["error"] for row in rows if not row["ok"])
    compared = [
        row["matches_sequential"]
        for row in rows
        if row["matches_sequential"] is not None
    ]
    has_slo = "slo_ttft_seconds" in settings or "slo_e2e_seconds" in settings
    return {
        "requests": len(rows),
        "succeeded": sum(row["ok"] for row in rows),
        "errors": dict(sorted(errors.items())),
        "error_rate": sum(errors.values()) / len(rows) if rows else None,
        "retried_requests": sum(row["attempts"] > 1 for row in rows),
        "samples": {name: len(values) for name, values in series.items()},
        "percentiles_seconds": {
            name: {f"p{q}": percentile(values, q) for q in MIN_SAMPLES}
            for name, values in series.items()
        },
        "goodput": sum(_good(row, settings) for row in rows) / len(rows)
        if has_slo and rows
        else None,
        "stream_agreement": sum(compared) / len(compared) if compared else None,
        "stream_compared": len(compared),
    }


def _sequential_tokens(evidence: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    result = {}
    for row in evidence["prompts"]:
        trial, _, prompt_id = str(row["id"]).partition(":")
        if trial == "0":
            result[prompt_id] = tuple(row["token_ids"])
    return result


def measure(
    session: Any,
    rows: Sequence[Mapping[str, Any]],
    settings: Mapping[str, Any],
    sequential: Mapping[str, Any],
) -> dict[str, Any]:
    """Stream the declared schedule and return bounded evidence."""

    stream = getattr(session, "infer_stream", None)
    if stream is None:
        raise RuntimeError("this runtime session cannot stream completions")
    reference = _sequential_tokens(sequential)
    retained = []
    for round_index in range(settings["rounds"]):
        for row in rows:
            request = InferenceRequest(
                prompt=row["prompt"], generation=row["generation"]
            )
            summary, tokens = stream(request)
            expected = reference.get(row["id"])
            retained.append(
                {
                    "id": row["id"],
                    "round": round_index,
                    **summary,
                    "matches_sequential": None
                    if tokens is None or expected is None or not summary["ok"]
                    else tuple(tokens) == expected,
                }
            )
    return {
        "schema": SCHEMA,
        "method": NAME,
        "method_version": VERSION,
        "boundary": BOUNDARY,
        "schedule": "one request at a time; every prompt once per round, in workload order",
        "settings": dict(settings),
        "min_samples": {f"p{q}": n for q, n in MIN_SAMPLES.items()},
        "requests": retained,
        "summary": summarize(retained, settings),
    }


def _evidence(record: RunRecord) -> Mapping[str, Any]:
    measurements = record.evidence.get("measurements")
    capture = (
        measurements.get("kv_fidelity.decode_time_trajectory")
        if isinstance(measurements, Mapping)
        else None
    )
    value = capture.get(EVIDENCE_KEY) if isinstance(capture, Mapping) else None
    if not isinstance(value, Mapping) or value.get("schema") != SCHEMA:
        raise ValueError(f"run {record.run_id!r} has no streaming latency evidence")
    return value


def _ratio(candidate: Any, reference: Any) -> float | None:
    if candidate is None or reference is None or reference <= 0:
        return None
    return float(candidate) / float(reference)


def compare(
    reference: Mapping[str, Any], candidate: Mapping[str, Any]
) -> dict[str, float]:
    values: dict[str, float | None] = {}
    for series in SERIES:
        for q in MIN_SAMPLES:
            values[f"{series}_p{q}_ratio"] = _ratio(
                candidate["percentiles_seconds"][series][f"p{q}"],
                reference["percentiles_seconds"][series][f"p{q}"],
            )
    values["candidate_error_rate"] = candidate["error_rate"]
    if candidate["error_rate"] is not None and reference["error_rate"] is not None:
        values["error_rate_delta"] = candidate["error_rate"] - reference["error_rate"]
    values["candidate_goodput"] = candidate["goodput"]
    if candidate["goodput"] is not None and reference["goodput"] is not None:
        values["goodput_delta"] = candidate["goodput"] - reference["goodput"]
    values["candidate_stream_agreement"] = candidate["stream_agreement"]
    return {name: value for name, value in values.items() if value is not None}


class StreamingLatencyAnalysis:
    """Compare streamed latency distributions, errors and goodput."""

    name = NAME
    version = VERSION

    def analyze(self, left: RunRecord, right: RunRecord) -> MeasurementResult:
        reference, candidate = _evidence(left), _evidence(right)
        if reference["settings"] != candidate["settings"]:
            raise ValueError(
                "reference and candidate used different streaming schedules"
            )
        values = compare(reference["summary"], candidate["summary"])
        metrics = {
            name: MetricSummary(
                definition=DEFINITIONS[name],
                value=value,
                aggregation="derived",
                coverage=1.0,
            )
            for name, value in values.items()
        }
        return MeasurementResult(
            metrics=metrics,
            evidence={
                "schema": COMPARISON_SCHEMA,
                "method": NAME,
                "method_version": VERSION,
                "boundary": BOUNDARY,
                "settings": dict(reference["settings"]),
                "reference": dict(reference["summary"]),
                "candidate": dict(candidate["summary"]),
                "unavailable": sorted(set(DEFINITIONS) - set(values)),
            },
        )
