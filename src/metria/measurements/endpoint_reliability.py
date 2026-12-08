"""Endpoint request reliability from retained HTTP attempts (#244 step 2).

Every endpoint request records its HTTP attempts (status and timing). With
a ``reliability`` block in the workload, Metria summarizes them per run and
compares the runs:

* **requests**: sequential, concurrent and scheduled requests, plus streamed
  ones (those retain only an attempt count);
* **retried requests**: requests that needed more than one attempt;
* **failed attempts** by class: transport or timeout (status 0), rate
  limited (429), server error (5xx) and other client errors (4xx).

Rates are withheld below ``min_requests`` (default 20), so a policy on them
fails closed with too little evidence. A request that never succeeded fails
the run itself (``EXECUTION_FAILED``); this measures the cost of the retries
that did succeed. Out-of-memory and scheduler errors are only visible as the
HTTP status the server returned. They are not read from the server.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

from ..models import MetricDefinition, MetricDirection, MetricSummary, RunRecord
from ..protocols import MeasurementResult

RELIABILITY_KEY = "reliability"
NAME = "metria.endpoint_reliability"
VERSION = "1"
COMPARISON_SCHEMA = "metria.endpoint_reliability_comparison.v1"
LOGS = (
    "invocations",
    "concurrent_invocations",
    "scheduled_invocations",
    "streaming_invocations",
    "fixed_context_invocations",
)
DEFINITIONS = MappingProxyType(
    {
        name: MetricDefinition(
            name, unit, MetricDirection.LOWER_IS_BETTER, NAME, VERSION
        )
        for name, unit in (
            ("candidate_retry_rate", "fraction"),
            ("candidate_failed_attempt_rate", "fraction"),
            ("retry_rate_delta", "fraction_delta"),
        )
    }
)


def reliability_settings(config: Mapping[str, Any]) -> dict[str, Any] | None:
    value = config.get(RELIABILITY_KEY)
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) - {"min_requests"}:
        raise ValueError("reliability accepts only min_requests")
    minimum = value.get("min_requests", 20)
    if (
        isinstance(minimum, bool)
        or not isinstance(minimum, int)
        or not 1 <= minimum <= 1_000_000
    ):
        raise ValueError(
            "reliability.min_requests must be an integer from 1 to 1000000"
        )
    return {"min_requests": minimum}


def _class(status: Any) -> str:
    if status == 0:
        return "transport_or_timeout"
    if status == 429:
        return "rate_limited"
    if isinstance(status, int) and 500 <= status <= 599:
        return "server_error"
    return "client_error"


def summarize(observed: Mapping[str, Any]) -> dict[str, Any]:
    requests = retried = attempts_total = failed = 0
    by_class: dict[str, int] = {}
    for log in LOGS:
        rows = observed.get(log, ())
        for row in (
            rows if isinstance(rows, Sequence) and not isinstance(rows, str) else ()
        ):
            attempts = row.get("attempts") if isinstance(row, Mapping) else None
            if isinstance(attempts, int) and not isinstance(attempts, bool):
                requests += 1
                attempts_total += attempts
                retried += attempts > 1
                continue
            if (
                not isinstance(attempts, Sequence)
                or isinstance(attempts, str)
                or not attempts
            ):
                continue
            requests += 1
            attempts_total += len(attempts)
            retried += len(attempts) > 1
            for attempt in attempts:
                status = attempt.get("status") if isinstance(attempt, Mapping) else None
                if status != 200:
                    failed += 1
                    name = _class(status)
                    by_class[name] = by_class.get(name, 0) + 1
    return {
        "requests": requests,
        "attempts": attempts_total,
        "retried_requests": retried,
        "failed_attempts": failed,
        "failed_by_class": dict(sorted(by_class.items())),
    }


class EndpointReliabilityAnalysis:
    """Compare retry and failed-attempt rates between the two deployments."""

    name = NAME
    version = VERSION

    def __init__(self, settings: Mapping[str, Any]) -> None:
        self.settings = dict(settings)

    def analyze(self, left: RunRecord, right: RunRecord) -> MeasurementResult:
        reference, candidate = summarize(left.observed), summarize(right.observed)
        minimum = self.settings["min_requests"]
        values: dict[str, float] = {}
        if reference["requests"] >= minimum and candidate["requests"] >= minimum:
            ref_rate = reference["retried_requests"] / reference["requests"]
            cand_rate = candidate["retried_requests"] / candidate["requests"]
            values = {
                "candidate_retry_rate": cand_rate,
                "candidate_failed_attempt_rate": candidate["failed_attempts"]
                / candidate["attempts"],
                "retry_rate_delta": cand_rate - ref_rate,
            }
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
                "settings": self.settings,
                "reference": reference,
                "candidate": candidate,
                "unavailable": sorted(set(DEFINITIONS) - set(values)),
                "boundary": "client-observed HTTP attempts; server-internal errors appear only as status codes",
            },
        )
