"""Versioned vLLM artifact comparison with a reference repeat."""

from __future__ import annotations

import hashlib
import io
import json

import pytest

from metria.benchmark_evidence import PRODUCER, compare_benchmarks
from metria.cli import main


def _files(tmp_path, candidate=None, repeat=None):
    base = {
        "metria_benchmark": PRODUCER,
        "metria_workload_sha256": "a" * 64,
        "metria_controls_sha256": "b" * 64,
        "metria_deployment_sha256": "c" * 64,
        "backend": "vllm",
        "model_id": "private-model-label",
        "tokenizer_id": "private-tokenizer-label",
        "request_rate": 30.0,
        "burstiness": 1.0,
        "max_concurrency": None,
        "num_prompts": 120,
        "completed": 120,
        "failed": 0,
        "duration": 6,
        "total_output_tokens": 240,
        "p95_ttft_ms": 90,
        "p95_e2el_ms": 500,
        "generated_texts": ["private generated text"],
    }
    configs = (
        base,
        {**base, "duration": 6.5, "p95_ttft_ms": 95, **(repeat or {})},
        {
            **base,
            "metria_deployment_sha256": "d" * 64,
            "p95_ttft_ms": 120,
            **(candidate or {}),
        },
    )
    paths = []
    for index, data in enumerate(configs):
        path = tmp_path / f"run-{index}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        paths.append(path)
    return paths


def test_comparison_binds_reports_and_measures_a_a_range(tmp_path):
    files = _files(tmp_path)
    result = compare_benchmarks(*files)
    ttft = result["metrics"]["p95_ttft_ms"]
    assert ttft["status"] == "above_reference_range"
    assert ttft["reference_range"] == [90, 95]
    assert ttft["difference_from_reference"] == 30
    assert result["metrics"]["requests_per_second"]["reference"] == 20
    assert result["metrics"]["output_tokens_per_second"]["reference"] == 40
    assert (
        result["runs"]["reference"]["sha256"]
        == hashlib.sha256(files[0].read_bytes()).hexdigest()
    )
    assert "private" not in json.dumps(result)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"request_rate": 31}, "request_rate"),
        ({"request_rate": "inf"}, "positive and finite"),
        ({"ramp_up_strategy": "linear"}, "fixed offered request rate"),
        ({"completed": 119}, "account for all"),
        ({"completed": True}, "nonnegative integer"),
        ({"duration": 0}, "positive and finite"),
        ({"p95_ttft_ms": -1}, "finite and nonnegative"),
        ({"p95_ttft_ms": 10**400}, "finite and nonnegative"),
        ({"metria_benchmark": "different-version"}, "producer metadata"),
        ({"metria_workload_sha256": "other"}, "SHA-256"),
        ({"metria_deployment_sha256": "c" * 64}, "candidate must differ"),
    ],
)
def test_invalid_or_incompatible_comparisons_are_refused(tmp_path, updates, message):
    with pytest.raises(ValueError, match=message):
        compare_benchmarks(*_files(tmp_path, candidate=updates))


def test_repeat_must_be_a_different_run_on_the_same_reference(tmp_path):
    ref, repeat, candidate = _files(
        tmp_path, repeat={"metria_deployment_sha256": "e" * 64}
    )
    with pytest.raises(ValueError, match="repeat must match"):
        compare_benchmarks(ref, repeat, candidate)
    with pytest.raises(ValueError, match="distinct run"):
        compare_benchmarks(ref, ref, candidate)


def test_failed_requests_preserve_error_rate_and_withhold_tail_latency(tmp_path):
    result = compare_benchmarks(
        *_files(tmp_path, candidate={"completed": 115, "failed": 5})
    )
    assert result["metrics"]["error_rate"]["candidate"] == 5 / 120
    assert result["metrics"]["p95_ttft_ms"] == {"status": "unavailable"}


def test_cli_retains_exact_comparison_and_refuses_overwrite(tmp_path):
    ref, repeat, candidate = _files(tmp_path, candidate={"p95_ttft_ms": 92})
    output = tmp_path / "decision.json"
    out, err = io.StringIO(), io.StringIO()
    args = [
        "benchmark",
        "--reference",
        str(ref),
        "--reference-repeat",
        str(repeat),
        "--candidate",
        str(candidate),
        "--output",
        str(output),
    ]
    assert main(args, stdout=out, stderr=err) == 0
    assert json.loads(output.read_text()) == json.loads(out.getvalue())
    assert (
        json.loads(out.getvalue())["metrics"]["p95_ttft_ms"]["status"]
        == "within_reference_range"
    )
    assert main(args, stdout=out, stderr=err) == 2
