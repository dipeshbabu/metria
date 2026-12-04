"""Declared arrival schedules for endpoint verification (#246 step 2)."""

from __future__ import annotations

import threading

import pytest

from metria.measurements import arrival_schedule as ar
from metria.policies import _TARGETS, PolicyCriterion, VerificationPolicy
from metria.preparation_endpoint import prepare_endpoint_recipe

from .test_endpoint_verify import _verify, servers  # noqa: F401


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ({"profile": "burst"}, "profile"),
        ("uniform", "profile"),
        ({"profile": "uniform", "requests": 5}, "rate_per_second"),
        ({"profile": "uniform", "rate_per_second": 2}, "requests"),
        ({"profile": "uniform", "rate_per_second": 2, "requests": 0}, "requests"),
        (
            {"profile": "uniform", "rate_per_second": 0, "requests": 5},
            "rate_per_second",
        ),
        (
            {"profile": "uniform", "rate_per_second": 2, "requests": 5, "seed": 1},
            "seed",
        ),
        (
            {
                "profile": "uniform",
                "rate_per_second": 2,
                "requests": 5,
                "offsets_seconds": [0],
            },
            "does not accept",
        ),
        ({"profile": "recorded"}, "offsets_seconds"),
        ({"profile": "recorded", "offsets_seconds": []}, "offsets_seconds"),
        ({"profile": "recorded", "offsets_seconds": [0, 2, 1]}, "non-decreasing"),
        ({"profile": "recorded", "offsets_seconds": [0, -1]}, "offsets_seconds"),
        (
            {"profile": "recorded", "offsets_seconds": [0], "rate_per_second": 1},
            "does not accept",
        ),
        (
            {
                "profile": "poisson",
                "rate_per_second": 2,
                "requests": 5,
                "max_in_flight": 0,
            },
            "max_in_flight",
        ),
        (
            {
                "profile": "poisson",
                "rate_per_second": 2,
                "requests": 5,
                "tolerance_seconds": True,
            },
            "tolerance",
        ),
    ],
)
def test_settings_are_validated(value, message):
    with pytest.raises(ValueError, match=message):
        ar.arrival_settings({"arrival": value})


def test_plans_are_deterministic():
    assert ar.arrival_settings({}) is None
    uniform = ar.arrival_settings(
        {"arrival": {"profile": "uniform", "rate_per_second": 4, "requests": 3}}
    )
    assert ar.plan(uniform) == [0.0, 0.25, 0.5]
    assert uniform["max_in_flight"] == 8 and uniform["tolerance_seconds"] == 0.05
    poisson = ar.arrival_settings(
        {
            "arrival": {
                "profile": "poisson",
                "rate_per_second": 10,
                "requests": 50,
                "seed": 7,
            }
        }
    )
    first = ar.plan(poisson)
    assert first == ar.plan(poisson) and first[0] == 0.0 and first == sorted(first)
    other = ar.plan({**poisson, "seed": 8})
    assert other != first
    assert 2 < first[-1] < 10  # about 49 gaps at 10/s
    recorded = ar.arrival_settings(
        {"arrival": {"profile": "recorded", "offsets_seconds": [0, 0, 1.5]}}
    )
    assert ar.plan(recorded) == [0.0, 0.0, 1.5]


class _Clock:
    """A fake clock: sleeping advances time; each request takes ``latency``."""

    def __init__(self):
        self.now = 0.0
        self.lock = threading.Lock()

    def __call__(self):
        with self.lock:
            return self.now

    def sleep(self, seconds):
        with self.lock:
            self.now += seconds


class _Session:
    def __init__(self, fail=()):
        self.calls = []
        self.fail = set(fail)

    def infer_timed(self, request):
        self.calls.append(request.prompt)
        if request.prompt in self.fail:
            raise ConnectionError("refused")
        return (1, 2), {"seconds": 0.2}


def _rows(n):
    return [{"id": f"p{i}", "prompt": f"x{i}", "generation": {}} for i in range(n)]


def test_replay_reuses_prompts_in_order_and_records_timing():
    clock = _Clock()
    session = _Session(fail={"x1"})
    settings = ar.arrival_settings(
        {"arrival": {"profile": "uniform", "rate_per_second": 10, "requests": 5}}
    )
    evidence = ar.replay(session, _rows(2), settings, clock=clock, sleep=clock.sleep)
    assert sorted(session.calls) == ["x0", "x0", "x0", "x1", "x1"]
    rows = evidence["requests"]
    assert [row["id"] for row in rows] == ["p0", "p1", "p0", "p1", "p0"]
    assert [round(row["planned_offset_seconds"], 6) for row in rows] == [
        0.0,
        0.1,
        0.2,
        0.3,
        0.4,
    ]
    assert all(abs(row["lateness_seconds"]) < 1e-9 for row in rows)
    summary = evidence["summary"]
    assert (summary["requests"], summary["errors"], summary["schedule_preserved"]) == (
        5,
        2,
        True,
    )
    assert (
        summary["error_rate"] == 0.4 and summary["e2e_p50_seconds"] is None
    )  # < 10 samples
    assert rows[1]["error"] == "ConnectionError"


def test_replay_guards():
    settings = ar.arrival_settings(
        {"arrival": {"profile": "uniform", "rate_per_second": 1, "requests": 1}}
    )
    with pytest.raises(RuntimeError, match="cannot replay"):
        ar.replay(object(), _rows(1), settings)
    with pytest.raises(ValueError, match="at least one"):
        ar.replay(_Session(), [], settings)


def _evidence(settings, lateness, ok=True):
    rows = [
        {
            "id": "p",
            "planned_offset_seconds": 0.0,
            "dispatched_offset_seconds": late,
            "lateness_seconds": late,
            "capacity_wait_seconds": 0.0,
            "ok": ok,
            "seconds": 0.1,
        }
        for late in lateness
    ]
    return {
        "settings": dict(settings),
        "requests": rows,
        "summary": ar.summarize(rows, settings),
    }


def test_gaps_expose_deviations_and_incomplete_evidence():
    settings = ar.arrival_settings(
        {"arrival": {"profile": "uniform", "rate_per_second": 1, "requests": 3}}
    )
    good = _evidence(settings, [0.0, 0.01, 0.02])
    assert ar.gaps(good, settings, [{}] * 3) == []
    late = _evidence(settings, [0.0, 0.2, 0.0])
    assert ar.gaps(late, settings, [{}] * 3) == [
        "the declared arrival schedule was not preserved: 1 of 3 requests were later than 0.05 s"
    ]
    assert "missing" in ar.gaps(None, settings, [])[0]
    assert (
        "does not match"
        in ar.gaps({**good, "settings": {"profile": "x"}}, settings, [])[0]
    )
    assert "incomplete" in ar.gaps(good, settings, [{}] * 2)[0]
    short = _evidence(settings, [0.0, 0.0])
    assert "incomplete" in ar.gaps(short, settings, [{}] * 2)[0]
    assert not ar.summarize(short["requests"], settings)["schedule_preserved"]


def test_analysis_compares_under_the_same_schedule():
    settings = ar.arrival_settings(
        {"arrival": {"profile": "uniform", "rate_per_second": 1, "requests": 20}}
    )

    class Record:
        run_id = "r"

        def __init__(self, evidence):
            self.evidence = {
                "measurements": {
                    "kv_fidelity.decode_time_trajectory": {ar.EVIDENCE_KEY: evidence}
                }
            }

    def make(seconds):
        evidence = _evidence(settings, [0.0] * 20)
        for row in evidence["requests"]:
            row["seconds"] = seconds
        evidence["summary"] = ar.summarize(evidence["requests"], settings)
        return {"schema": ar.SCHEMA, **evidence}

    result = ar.ArrivalScheduleAnalysis().analyze(Record(make(0.1)), Record(make(0.2)))
    assert result.metrics["e2e_p50_ratio"].value == pytest.approx(2.0)
    assert result.metrics["candidate_error_rate"].value == 0.0
    other = make(0.1)
    other["settings"] = {**settings, "max_in_flight": 2}
    with pytest.raises(ValueError, match="different arrival schedules"):
        ar.ArrivalScheduleAnalysis().analyze(Record(make(0.1)), Record(other))
    with pytest.raises(ValueError, match="no arrival schedule evidence"):
        ar.ArrivalScheduleAnalysis().analyze(Record({"schema": "x"}), Record(make(0.1)))


def test_policy_targets_are_registered_and_staged():
    for name in ar.DEFINITIONS:
        target = _TARGETS["arrival." + name]
        assert target.qualification == "staged" and target.analysis == ar.NAME


def _gaps(manifest):
    return [
        gap
        for record in manifest["records"].values()
        for gap in record.get("evidence_gaps", [])
    ]


def _recipe(tmp_path, arrival, policy):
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
        arrival=arrival,
    )


def test_endpoint_arrival_schedule_end_to_end(servers, tmp_path):  # noqa: F811
    policy = VerificationPolicy(
        (
            PolicyCriterion("quality.candidate_pass_rate", "1", minimum=1.0),
            PolicyCriterion("arrival.candidate_error_rate", "1", maximum=0.0),
            PolicyCriterion("arrival.e2e_p50_ratio", "1", maximum=50.0),
        )
    )
    arrival = {
        "profile": "poisson",
        "rate_per_second": 40,
        "requests": 12,
        "seed": 3,
        "tolerance_seconds": 2.0,
    }
    manifest = _verify(_recipe(tmp_path, arrival, policy), tmp_path / "out").manifest
    assert manifest["verdict"] == "PASS", _gaps(manifest)
    analysis = next(a for a in manifest["analyses"] if a["name"] == ar.NAME)
    assert analysis["diagnostics"]["reference"]["requests"] == 12
    assert analysis["diagnostics"]["candidate"]["schedule_preserved"] is True
    for deployment in servers:
        assert len([b for b in deployment.bodies if not b.get("stream")]) >= 12


def test_unpreserved_schedule_is_an_evidence_gap(servers, tmp_path):  # noqa: F811
    policy = VerificationPolicy(
        (PolicyCriterion("quality.candidate_pass_rate", "1", minimum=1.0),)
    )
    # Everything arrives at once with one slot: most requests must wait and arrive late.
    arrival = {
        "profile": "recorded",
        "offsets_seconds": [0.0] * 6,
        "max_in_flight": 1,
        "tolerance_seconds": 0.001,
    }
    recipe = _recipe(tmp_path, {**arrival}, policy)
    recipe_settings = recipe.measurement_configs["kv_fidelity.decode_time_trajectory"][
        "arrival"
    ]
    assert recipe_settings["profile"] == "recorded"
    manifest = _verify(recipe, tmp_path / "out").manifest
    assert manifest["verdict"] == "INSUFFICIENT_EVIDENCE"
    assert any(
        "arrival schedule was not preserved" in gap for gap in _gaps(manifest)
    ), _gaps(manifest)


def test_preparation_flags(tmp_path):
    import argparse

    from metria import preparation_endpoint as pe

    args = argparse.Namespace(
        arrival_profile="poisson",
        arrival_rate=5.0,
        arrival_requests=20,
        arrival_seed=9,
        arrival_max_in_flight=4,
        arrival_tolerance=0.1,
    )
    assert pe._arrival_options(args) == {
        "profile": "poisson",
        "rate_per_second": 5.0,
        "requests": 20,
        "max_in_flight": 4,
        "tolerance_seconds": 0.1,
        "seed": 9,
    }
    none = argparse.Namespace(
        arrival_profile=None,
        arrival_rate=None,
        arrival_requests=None,
        arrival_seed=None,
        arrival_max_in_flight=8,
        arrival_tolerance=0.05,
    )
    assert pe._arrival_options(none) is None
    with pytest.raises(ValueError, match="--arrival-profile"):
        pe._arrival_options(argparse.Namespace(**{**vars(none), "arrival_rate": 2.0}))
