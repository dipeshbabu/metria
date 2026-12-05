"""Endpoint request reliability from retained HTTP attempts (#244 step 2)."""

from __future__ import annotations

import pytest

from metria.measurements import endpoint_reliability as er
from metria.policies import _TARGETS, PolicyCriterion, VerificationPolicy
from metria.preparation_endpoint import prepare_endpoint_recipe

from .test_endpoint_verify import _verify, servers  # noqa: F401


def test_settings():
    assert er.reliability_settings({}) is None
    assert er.reliability_settings({"reliability": {}}) == {"min_requests": 20}
    assert er.reliability_settings({"reliability": {"min_requests": 3}}) == {
        "min_requests": 3
    }
    for value, match in (
        ("yes", "only"),
        ({"x": 1}, "only"),
        ({"min_requests": 0}, "min_requests"),
        ({"min_requests": True}, "min_requests"),
    ):
        with pytest.raises(ValueError, match=match):
            er.reliability_settings({"reliability": value})


def _attempts(*statuses):
    return {"attempts": [{"status": s} for s in statuses]}


def test_summary_classifies_failed_attempts():
    observed = {
        "invocations": [_attempts(200), _attempts(503, 200), _attempts(0, 429, 200)],
        "concurrent_invocations": [_attempts(404, 200)],
        "scheduled_invocations": [{"attempts": []}, {"no": "attempts"}],
        "streaming_invocations": [{"attempts": 2}, {"attempts": 1}],
        "unrelated": [_attempts(500)],
    }
    assert er.summarize(observed) == {
        "requests": 6,
        "attempts": 11,
        "retried_requests": 4,
        "failed_attempts": 4,
        "failed_by_class": {
            "client_error": 1,
            "rate_limited": 1,
            "server_error": 1,
            "transport_or_timeout": 1,
        },
    }
    assert er.summarize({"invocations": "bad"})["requests"] == 0


class _Record:
    def __init__(self, observed):
        self.observed = observed


def test_analysis_withholds_rates_below_the_minimum():
    clean = _Record({"invocations": [_attempts(200)] * 20})
    flaky = _Record({"invocations": [_attempts(503, 200)] * 5 + [_attempts(200)] * 15})
    result = er.EndpointReliabilityAnalysis({"min_requests": 20}).analyze(clean, flaky)
    assert result.metrics["candidate_retry_rate"].value == 0.25
    assert result.metrics["candidate_failed_attempt_rate"].value == pytest.approx(
        5 / 25
    )
    assert result.metrics["retry_rate_delta"].value == 0.25
    small = er.EndpointReliabilityAnalysis({"min_requests": 21}).analyze(clean, flaky)
    assert small.metrics == {} and len(small.evidence["unavailable"]) == 3


def test_policy_targets_are_registered_and_staged():
    for name in er.DEFINITIONS:
        target = _TARGETS["reliability." + name]
        assert target.qualification == "staged" and target.analysis == er.NAME


def _recipe(tmp_path, policy, minimum):
    prompts = [
        {
            "id": f"p{i}",
            "prompt": "ab" + "c" * i,
            "checks": [{"id": "a", "kind": "nonempty"}],
        }
        for i in range(2)
    ]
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
        reliability={"min_requests": minimum},
    )


def _analysis(manifest):
    return next(a for a in manifest["analyses"] if a["name"] == er.NAME)


def test_end_to_end_retries_fail_a_retry_budget(servers, tmp_path):  # noqa: F811
    servers[1].failures = 2  # the candidate returns two retryable errors
    policy = VerificationPolicy(
        (
            PolicyCriterion("quality.candidate_pass_rate", "1", minimum=1.0),
            PolicyCriterion("reliability.candidate_retry_rate", "1", maximum=0.0),
        )
    )
    manifest = _verify(_recipe(tmp_path, policy, 2), tmp_path / "out").manifest
    assert manifest["verdict"] == "FAIL", manifest["policy"]
    candidate = _analysis(manifest)["diagnostics"]["candidate"]
    assert candidate["retried_requests"] >= 1 and candidate["failed_attempts"] == 2


def test_end_to_end_too_few_requests_fail_closed(servers, tmp_path):  # noqa: F811
    policy = VerificationPolicy(
        (
            PolicyCriterion("quality.candidate_pass_rate", "1", minimum=1.0),
            PolicyCriterion("reliability.candidate_retry_rate", "1", maximum=0.5),
        )
    )
    manifest = _verify(_recipe(tmp_path, policy, 1000), tmp_path / "out").manifest
    assert manifest["verdict"] == "INSUFFICIENT_EVIDENCE", manifest["policy"]
    assert "candidate_retry_rate" in _analysis(manifest)["diagnostics"]["unavailable"]
