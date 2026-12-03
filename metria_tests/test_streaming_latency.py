"""Streaming latency measurement, comparison and policy gating (#243)."""

from __future__ import annotations

import pytest
from metria_tests.test_endpoint_verify import _verify, servers  # noqa: F401

from metria.measurements import streaming_latency as sl
from metria.policies import _TARGETS, PolicyCriterion, VerificationPolicy
from metria.preparation_endpoint import prepare_endpoint_recipe


def _row(ok=True, first=0.1, end=0.5, tokens=5, error=None, attempts=1, matches=True):
    return {
        "ok": ok,
        "error": error,
        "first_event_seconds": first if ok else None,
        "end_seconds": end if ok else None,
        "completion_tokens": tokens if ok else None,
        "attempts": attempts,
        "matches_sequential": matches if ok else None,
    }


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ([], "accepts only"),
        ({"rounds": 0}, "rounds"),
        ({"rounds": 201}, "rounds"),
        ({"rounds": True}, "rounds"),
        ({"rounds": 2, "slo_ttft_seconds": 0}, "slo_ttft_seconds"),
        ({"rounds": 2, "slo_e2e_seconds": float("inf")}, "slo_e2e_seconds"),
        ({"rounds": 2, "slo_ttft_seconds": "1"}, "slo_ttft_seconds"),
        ({"rounds": 2, "p99": 1}, "accepts only"),
    ],
)
def test_settings_are_validated(value, message):
    with pytest.raises(ValueError, match=message):
        sl.streaming_settings({"streaming": value})


def test_settings_defaults():
    assert sl.streaming_settings({}) is None
    assert sl.streaming_settings({"streaming": {}}) == {"rounds": 3}
    assert sl.streaming_settings(
        {"streaming": {"rounds": 5, "slo_e2e_seconds": 2}}
    ) == {
        "rounds": 5,
        "slo_e2e_seconds": 2.0,
    }


def test_percentiles_interpolate_and_respect_minimum_samples():
    values = [float(v) for v in range(1, 101)]
    assert sl.percentile(values, 50) == pytest.approx(50.5)
    assert sl.percentile(values, 99) == pytest.approx(99.01)
    assert sl.percentile(values[:99], 99) is None
    assert sl.percentile(values[:19], 95) is None
    assert sl.percentile(values[:10], 50) == pytest.approx(5.5)
    assert sl.percentile(values[:9], 50) is None
    assert sl.percentile([3.0] * 10, 50) == 3.0


def test_summary_counts_errors_goodput_and_native_tpot_only():
    rows = [
        _row(first=0.1, end=0.5, tokens=5),
        _row(first=0.2, end=2.0, tokens=1),  # one token: no TPOT
        _row(first=0.3, end=0.9, tokens=None, matches=None),  # no native tokens
        _row(ok=False, error="deadline"),
        _row(ok=False, error="partial"),
        _row(first=0.1, end=0.4, tokens=4, attempts=2, matches=False),
    ]
    summary = sl.summarize(
        rows, {"rounds": 1, "slo_ttft_seconds": 0.25, "slo_e2e_seconds": 1.0}
    )
    assert summary["requests"] == 6 and summary["succeeded"] == 4
    assert summary["errors"] == {"deadline": 1, "partial": 1}
    assert summary["error_rate"] == pytest.approx(2 / 6)
    assert summary["retried_requests"] == 1
    assert summary["samples"] == {"ttft": 4, "e2e": 4, "tpot": 2}
    # Good: rows 0 and 5 (row 1 misses e2e SLO, row 2 misses TTFT SLO).
    assert summary["goodput"] == pytest.approx(2 / 6)
    assert summary["stream_agreement"] == pytest.approx(2 / 3)
    assert all(
        value is None for value in summary["percentiles_seconds"]["tpot"].values()
    )


def test_goodput_is_absent_without_slos_and_empty_runs_are_safe():
    assert sl.summarize([_row()], {"rounds": 1})["goodput"] is None
    empty = sl.summarize([], {"rounds": 1})
    assert empty["error_rate"] is None and empty["stream_agreement"] is None


def test_comparison_withholds_unavailable_ratios():
    reference = sl.summarize([_row(first=0.1, end=0.5)] * 20, {"rounds": 1})
    candidate = sl.summarize(
        [_row(first=0.2, end=0.5)] * 19 + [_row(ok=False, error="transport")],
        {"rounds": 1},
    )
    values = sl.compare(reference, candidate)
    assert values["ttft_p50_ratio"] == pytest.approx(2.0)
    assert "ttft_p95_ratio" not in values  # candidate has 19 TTFT samples
    assert "ttft_p99_ratio" not in values
    assert values["candidate_error_rate"] == pytest.approx(0.05)
    assert values["error_rate_delta"] == pytest.approx(0.05)
    assert "candidate_goodput" not in values
    zero = sl.summarize([_row(first=0.0, end=0.0, tokens=1)] * 10, {"rounds": 1})
    assert "ttft_p50_ratio" not in sl.compare(zero, candidate)


def test_policy_targets_are_registered_and_staged():
    for name, definition in sl.DEFINITIONS.items():
        target = _TARGETS["streaming." + name]
        assert target.metric == definition and target.qualification == "staged"
    assert _TARGETS["streaming.error_rate_delta"].domain_min == -1.0
    assert _TARGETS["streaming.ttft_p99_ratio"].domain_max is None


def _recipe(tmp_path, *, rounds, policy, slo=None):
    prompts = [
        {
            "id": f"p{i}",
            "prompt": "ab" + "c" * i,
            "checks": [{"id": "a", "kind": "nonempty"}],
        }
        for i in range(2)
    ]
    streaming = {"rounds": rounds, **(slo or {})}
    return prepare_endpoint_recipe(
        model_id="served-model",
        tokenizer_dir=tmp_path / "tok",
        prompts=prompts,
        reference_url_env="REF_URL",
        candidate_url_env="CAND_URL",
        reference_key_env="REF_KEY",
        candidate_key_env="CAND_KEY",
        reference_declared={"kv_cache_dtype": "auto"},
        candidate_declared={"kv_cache_dtype": "fp8"},
        policy=policy,
        max_tokens=3,
        streaming=streaming,
    )


def test_endpoint_streaming_end_to_end_with_coalescing(servers, tmp_path):  # noqa: F811
    reference, candidate = servers
    candidate.stream_chunk = 2  # candidate coalesces tokens into fewer events
    policy = VerificationPolicy(
        (
            PolicyCriterion("quality.candidate_pass_rate", "1", minimum=1.0),
            PolicyCriterion("streaming.ttft_p50_ratio", "1", maximum=50.0),
            PolicyCriterion("streaming.candidate_error_rate", "1", maximum=0.0),
            PolicyCriterion("streaming.candidate_stream_agreement", "1", minimum=1.0),
            PolicyCriterion("streaming.candidate_goodput", "1", minimum=0.9),
        )
    )
    recipe = _recipe(tmp_path, rounds=10, policy=policy, slo={"slo_e2e_seconds": 30})
    manifest = _verify(recipe, tmp_path / "out").manifest
    assert manifest["verdict"] == "PASS", manifest["policy"]
    analysis = next(a for a in manifest["analyses"] if a["name"] == sl.NAME)
    diagnostics = analysis["diagnostics"]
    assert diagnostics["reference"]["requests"] == 20
    assert diagnostics["candidate"]["samples"]["tpot"] == 20
    assert "ttft_p99_ratio" in diagnostics["unavailable"]  # 20 < 100 samples
    streamed = [b for b in candidate.bodies if b.get("stream")]
    assert len(streamed) == 20


def test_p99_policy_fails_closed_without_enough_samples(servers, tmp_path):  # noqa: F811
    policy = VerificationPolicy(
        (
            PolicyCriterion("quality.candidate_pass_rate", "1", minimum=1.0),
            PolicyCriterion("streaming.e2e_p99_ratio", "1", maximum=1.5),
        )
    )
    manifest = _verify(
        _recipe(tmp_path, rounds=2, policy=policy), tmp_path / "out"
    ).manifest
    assert manifest["verdict"] != "PASS"
    result = {
        row["criterion"]["target"]: row["result"]
        for row in manifest["policy"]["criteria"]
    }
    assert result["streaming.e2e_p99_ratio"] == "INSUFFICIENT_EVIDENCE"


def test_stream_errors_are_measured_not_hidden(servers, tmp_path):  # noqa: F811
    _, candidate = servers
    policy = VerificationPolicy(
        (
            PolicyCriterion("quality.candidate_pass_rate", "1", minimum=1.0),
            PolicyCriterion("streaming.candidate_error_rate", "1", maximum=0.0),
        )
    )
    recipe = _recipe(tmp_path, rounds=1, policy=policy)
    original = candidate.completion

    def failing(body, **kwargs):
        if body.get("stream"):
            candidate.failures = 99  # every streamed attempt returns 503
        return original(body, **kwargs)

    candidate.completion = failing
    manifest = _verify(recipe, tmp_path / "out").manifest
    assert manifest["verdict"] == "FAIL"
    analysis = next(a for a in manifest["analyses"] if a["name"] == sl.NAME)
    candidate_summary = analysis["diagnostics"]["candidate"]
    # The first stream is served before the hook trips; the second fails.
    assert candidate_summary["errors"] == {"http_status": 1}
    assert candidate_summary["error_rate"] == 0.5


def _record(streaming_evidence, observed_count, *, prompts=4, trials=2):
    from types import SimpleNamespace

    capture = {"n_prompts": prompts, "workload": {"measured_trials": trials}}
    if streaming_evidence is not None:
        capture[sl.EVIDENCE_KEY] = streaming_evidence
    return SimpleNamespace(
        run_id="run-0001",
        evidence={"measurements": {"kv_fidelity.decode_time_trajectory": capture}},
        observed={"streaming_invocations": [{}] * observed_count},
    )


def test_streaming_gaps_detect_missing_or_incomplete_schedules():
    from metria.verification_endpoint import _streaming_gaps

    settings = {"rounds": 3}
    good = {"schema": sl.SCHEMA, "settings": settings, "requests": [{}] * 6}
    assert _streaming_gaps(_record(good, 6), settings) == []
    for record in (
        _record(None, 0),
        _record({**good, "requests": [{}] * 5}, 5),
        _record(good, 5),
        _record({**good, "settings": {"rounds": 2}}, 6),
        _record({**good, "settings": None}, 6),
        _record({**good, "requests": None}, 6),
        _record(good, 6, trials=0),
    ):
        assert _streaming_gaps(record, settings) == [
            "declared streaming schedule evidence is missing or incomplete"
        ]


def test_measure_and_analysis_guard_their_inputs():
    with pytest.raises(RuntimeError, match="cannot stream"):
        sl.measure(object(), [], {"rounds": 1}, {"prompts": []})
    analysis = sl.StreamingLatencyAnalysis()
    with pytest.raises(ValueError, match="no streaming latency evidence"):
        analysis.analyze(_record(None, 0), _record(None, 0))
    summary = sl.summarize([_row()], {"rounds": 1})
    left = _record(
        {"schema": sl.SCHEMA, "settings": {"rounds": 1}, "summary": summary}, 1
    )
    right = _record(
        {"schema": sl.SCHEMA, "settings": {"rounds": 2}, "summary": summary}, 1
    )
    with pytest.raises(ValueError, match="different streaming schedules"):
        analysis.analyze(left, right)


def test_preparation_flags():
    from types import SimpleNamespace

    from metria.preparation_endpoint import _streaming_options

    def args(**values):
        return SimpleNamespace(
            **{"streaming_rounds": None, "slo_ttft": None, "slo_e2e": None, **values}
        )

    assert _streaming_options(args()) is None
    assert _streaming_options(args(streaming_rounds=4, slo_ttft=0.5)) == {
        "rounds": 4,
        "slo_ttft_seconds": 0.5,
    }
    with pytest.raises(ValueError, match="require --streaming-rounds"):
        _streaming_options(args(slo_e2e=2.0))
