"""Offline comparison of one pinned vLLM benchmark format with an A/A control."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from ._numbers import is_finite
from .onboarding import _json

SCHEMA = "metria.benchmark_comparison.v1"
PRODUCER = "vllm.bench.serve/0.30.0"
_MAX_BYTES = 16 * 1024 * 1024
_HASH = re.compile(r"[0-9a-f]{64}")
_MIN_P95_COMPLETIONS = 100


@dataclass(frozen=True)
class BenchmarkRun:
    sha256: str
    deployment: str
    controls: Mapping[str, Any]
    completed: int
    failed: int
    metrics: Mapping[str, float | None]


def _count(data: Mapping[str, Any], name: str) -> int:
    value = data.get(name)
    if type(value) is not int or not 0 <= value < 2**53:
        raise ValueError(f"{name} must be a nonnegative integer below 2**53")
    return value


def _positive(data: Mapping[str, Any], name: str) -> float:
    value = data.get(name)
    if not isinstance(value, (int, float)) or not is_finite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def _digest(data: Mapping[str, Any], name: str) -> str:
    value = data.get(name)
    if not isinstance(value, str) or not _HASH.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _label(data: Mapping[str, Any], name: str) -> str:
    value = data.get(name)
    if not isinstance(value, str) or not value.strip() or len(value) > 1024:
        raise ValueError(f"{name} must be a bounded nonempty string")
    return value


def _controls(data: Mapping[str, Any]) -> dict[str, Any]:
    if data.get("metria_benchmark") != PRODUCER:
        raise ValueError("missing expected vLLM 0.30.0 benchmark producer metadata")
    if "ramp_up_strategy" in data:
        raise ValueError("only a fixed offered request rate is supported")
    concurrency = data.get("max_concurrency")
    if "max_concurrency" not in data or (
        concurrency is not None and (type(concurrency) is not int or concurrency <= 0)
    ):
        raise ValueError("max_concurrency must be a positive integer or null")
    return {
        "workload": _digest(data, "metria_workload_sha256"),
        "method": _digest(data, "metria_controls_sha256"),
        "backend": _label(data, "backend"),
        "model": _label(data, "model_id"),
        "tokenizer": _label(data, "tokenizer_id"),
        "request_rate": _positive(data, "request_rate"),
        "burstiness": _positive(data, "burstiness"),
        "max_concurrency": concurrency,
        "num_prompts": _count(data, "num_prompts"),
    }


def _rate(count: int, duration: float) -> float | None:
    result = count / duration
    return result if math.isfinite(result) else None


def _p95(data: Mapping[str, Any], name: str, complete_sample: bool) -> float | None:
    value = data.get(name)
    if value is None:
        return None
    if not is_finite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative when supplied")
    return float(value) if complete_sample and value > 0 else None


def _run(path: Path) -> BenchmarkRun:
    if not path.is_file():
        raise ValueError("benchmark input must name a regular file")
    with path.open("rb") as stream:
        data = stream.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise ValueError("benchmark report exceeds the 16 MiB limit")
    try:
        result = _json(data.decode("utf-8"))
    except ValueError:
        raise ValueError("benchmark report must contain strict UTF-8 JSON") from None
    if not isinstance(result, Mapping):
        raise ValueError("benchmark report must be a single JSON object")
    controls = _controls(result)
    completed = _count(result, "completed")
    failed = _count(result, "failed")
    if not controls["num_prompts"] or completed + failed != controls["num_prompts"]:
        raise ValueError("benchmark did not account for all scheduled requests")
    complete_sample = failed == 0 and completed >= _MIN_P95_COMPLETIONS
    duration = _positive(result, "duration")
    return BenchmarkRun(
        hashlib.sha256(data).hexdigest(),
        _digest(result, "metria_deployment_sha256"),
        controls,
        completed,
        failed,
        {
            "requests_per_second": _rate(completed, duration),
            "output_tokens_per_second": _rate(
                _count(result, "total_output_tokens"), duration
            ),
            "error_rate": failed / controls["num_prompts"],
            "p95_ttft_ms": _p95(result, "p95_ttft_ms", complete_sample),
            "p95_e2el_ms": _p95(result, "p95_e2el_ms", complete_sample),
        },
    )


def _delta(
    reference: float | None, repeat: float | None, candidate: float | None
) -> dict[str, Any]:
    if reference is None or repeat is None or candidate is None:
        return {"status": "unavailable"}
    floor, ceiling = sorted((reference, repeat))
    status = "within_reference_range"
    if candidate < floor:
        status = "below_reference_range"
    elif candidate > ceiling:
        status = "above_reference_range"
    return {
        "status": status,
        "reference": reference,
        "reference_repeat": repeat,
        "candidate": candidate,
        "reference_range": [floor, ceiling],
        "difference_from_reference": candidate - reference,
    }


def compare_benchmarks(
    reference: Path, reference_repeat: Path, candidate: Path
) -> dict[str, Any]:
    """Summarize measurements without asserting statistical or release eligibility."""
    runs = {
        role: _run(path)
        for role, path in (
            ("reference", reference),
            ("reference_repeat", reference_repeat),
            ("candidate", candidate),
        )
    }
    left, again, right = runs.values()
    if len({run.sha256 for run in runs.values()}) != len(runs):
        raise ValueError("each benchmark must come from a distinct run")
    if left.deployment != again.deployment or left.deployment == right.deployment:
        raise ValueError(
            "the repeat must match the reference deployment and the candidate must differ"
        )
    differences = [
        key
        for key in left.controls
        if left.controls[key] != again.controls[key]
        or left.controls[key] != right.controls[key]
    ]
    if differences:
        raise ValueError("benchmark controls differ: " + ", ".join(differences))
    return {
        "schema": SCHEMA,
        "producer": PRODUCER,
        "interpretation": "Descriptive comparison using operator-supplied control digests. A single repeat does not quantify uncertainty or approve promotion.",
        "workload_sha256": left.controls["workload"],
        "controls_sha256": left.controls["method"],
        "runs": {
            role: {
                "sha256": run.sha256,
                "deployment_sha256": run.deployment,
                "completed": run.completed,
                "failed": run.failed,
            }
            for role, run in runs.items()
        },
        "metrics": {
            name: _delta(left.metrics[name], again.metrics[name], right.metrics[name])
            for name in left.metrics
        },
    }


def add_benchmark_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "benchmark", help="compare retained vLLM benchmark runs with a reference repeat"
    )
    for field in ("reference", "reference-repeat", "candidate"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="write a new JSON comparison file")


def benchmark_command(args: Any, stdout: TextIO) -> int:
    result = compare_benchmarks(args.reference, args.reference_repeat, args.candidate)
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        from .verification import _write_atomic

        _write_atomic(args.output, text)
    stdout.write(text)
    return 0
