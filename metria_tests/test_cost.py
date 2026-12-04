"""Explicit cost model: validation, edge cases and fail-closed gating (#244)."""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path

import pytest

from metria import cost
from metria.cli import main

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "artifacts/qualification/endpoint-cpu/identical"


def _pricing(**changes):
    value = {
        "schema": "metria.pricing.v1",
        "currency": "USD",
        "source": "example list prices",
        "as_of": "2026-12-01",
        "kind": "estimate",
        "reference": {"unit": "gpu_hour", "price": 0.8, "gpus": 1},
        "candidate": {"unit": "gpu_hour", "price": 0.8, "gpus": 1},
    }
    value.update(changes)
    return value


def _record(samples, token_counts, *, warmups=1, passed=None):
    capture = {
        "workload": {"warmup_trials": warmups, "samples": samples},
        "prompts": [{"token_count": count} for count in token_counts],
    }
    if passed is not None:
        capture["task_checks"] = {"status": "available", "passed": passed}
    return {
        "evidence": {"measurements": {"kv_fidelity.decode_time_trajectory": capture}}
    }


def _sample(seconds, prompt_tokens=10, measured=True):
    return {"seconds": seconds, "prompt_tokens": prompt_tokens, "measured": measured}


GPU = {"unit": "gpu_hour", "price": 3.6, "gpus": 2}
TOKENS = {"unit": "per_million_tokens", "input": 1.0, "output": 4.0}


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"schema": "x"}, "metria.pricing.v1"),
        ({"currency": "usd"}, "ISO 4217"),
        ({"currency": "US"}, "ISO 4217"),
        ({"source": " "}, "source"),
        ({"source": "x" * 501}, "source"),
        ({"as_of": "yesterday"}, "ISO date"),
        ({"as_of": None}, "ISO date"),
        ({"kind": "guess"}, "kind"),
        ({"reference": {"unit": "gpu_hour", "price": -1, "gpus": 1}}, "nonnegative"),
        (
            {"reference": {"unit": "gpu_hour", "price": float("nan"), "gpus": 1}},
            "finite",
        ),
        ({"reference": {"unit": "gpu_hour", "price": True, "gpus": 1}}, "finite"),
        ({"reference": {"unit": "gpu_hour", "price": 1, "gpus": 0}}, "gpus"),
        ({"reference": {"unit": "gpu_hour", "price": 1}}, "exactly price and gpus"),
        (
            {"reference": {"unit": "per_million_tokens", "output": 1}},
            "exactly input and output",
        ),
        ({"reference": {"unit": "per_hour"}}, "unit must be"),
        ({"reference": []}, "must be an object"),
    ],
)
def test_pricing_is_validated(changes, match):
    with pytest.raises(cost.CostError, match=match):
        cost.validate_pricing(_pricing(**changes))
    with pytest.raises(cost.CostError, match="exactly"):
        cost.validate_pricing({**_pricing(), "discount": 0.1})


def test_gpu_hour_cost_is_a_single_stream_upper_bound():
    record = _record([_sample(1.8), _sample(1.8)], [10, 30], passed=4)
    result = cost.role_cost(record, GPU)
    # 3.6 per GPU-hour x 2 GPUs x 3.6 s = 0.0072
    assert result["total"] == pytest.approx(0.0072)
    assert result["per_million_output_tokens"] == pytest.approx(0.0072 / 40 * 1e6)
    assert result["per_passed_check"] == pytest.approx(0.0018)
    assert result["basis"] == "single_stream_upper_bound"
    assert result["steady_state_per_million_output_tokens"] is None


def test_token_pricing_and_missing_prompt_counts():
    record = _record([_sample(1, 100), _sample(1, 300)], [50, 50])
    result = cost.role_cost(record, TOKENS)
    assert result["total"] == pytest.approx((400 * 1.0 + 100 * 4.0) / 1e6)
    missing = _record([_sample(1, None), _sample(1, 300)], [50, 50])
    assert cost.role_cost(missing, TOKENS)["available"] is False
    output_only = {"unit": "per_million_tokens", "input": 0.0, "output": 4.0}
    assert cost.role_cost(missing, output_only)["total"] == pytest.approx(400 / 1e6)


def test_zero_denominators_are_withheld_not_estimated():
    record = _record([_sample(1)], [0], passed=0)
    result = cost.role_cost(record, GPU)
    assert result["per_million_output_tokens"] is None
    assert result["per_passed_check"] is None


@pytest.mark.parametrize(
    "record",
    [
        {},
        _record([], []),
        _record([_sample(1)], [10, 20]),
        _record([_sample(-1)], [10]),
        _record([_sample(float("inf"))], [10]),
        _record([_sample(True)], [10]),
        _record([_sample(1)], [None]),
        _record([_sample(1)], [True]),
    ],
)
def test_missing_or_malformed_usage_is_unavailable(record):
    result = cost.role_cost(record, GPU)
    assert result == {
        "available": False,
        "reason": "no per-request token and timing evidence",
    }


def test_warmup_samples_are_excluded_and_cold_start_has_a_steady_state():
    samples = [_sample(9.0, measured=False), _sample(40.0), _sample(1.0), _sample(1.0)]
    record = _record(samples, [10, 10, 10], warmups=0)
    result = cost.role_cost(record, GPU)
    assert result["requests"] == 3 and result["request_seconds"] == pytest.approx(42.0)
    assert result["cold_start_included"] is True
    steady = 3.6 * 2 * 2.0 / 3600 / 20 * 1e6
    assert result["steady_state_per_million_output_tokens"] == pytest.approx(steady)


def test_comparison_uses_steady_state_and_rejects_mixed_bases():
    cold = cost.role_cost(
        _record([_sample(40.0), _sample(1.0)], [10, 10], warmups=0), GPU
    )
    warm = cost.role_cost(_record([_sample(1.0), _sample(1.0)], [10, 10]), GPU)
    comparison = cost._comparison(cold, warm)
    assert comparison["per_million_output_tokens_basis"] == "steady_state"
    assert comparison["per_million_output_tokens_ratio"] == pytest.approx(1.0)
    assert "per_passed_check_ratio" not in comparison
    tokens = cost.role_cost(_record([_sample(1.0)], [10]), TOKENS)
    assert "different bases" in cost._comparison(warm, tokens)["unavailable"]
    missing = {"available": False, "reason": "x"}
    assert "unavailable" in cost._comparison(missing, warm)


def test_real_bundle_identical_servers_compare_as_equal():
    report = cost.estimate(BUNDLE, _pricing())
    assert report["schema"] == cost.SCHEMA and report["verdict"]
    # Totals differ only because the reference paid a cold start.
    assert report["reference"]["cold_start_included"] is True
    ratio = report["comparison"]["per_million_output_tokens_ratio"]
    assert 0.8 < ratio < 1.25
    text = cost.render(report)
    assert "steady state" in text.replace("_", " ") and "estimates" in text


def _cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = main([str(a) for a in argv], stdout=out, stderr=err)
    return code, out.getvalue() + err.getvalue()


def test_cli_gate_fails_closed(tmp_path):
    pricing = tmp_path / "pricing.json"
    pricing.write_text(json.dumps(_pricing()))
    code, output = _cli("cost", BUNDLE, "--pricing", pricing, "--json")
    assert code == 0 and json.loads(output)["pricing"]["currency"] == "USD"
    assert _cli("cost", BUNDLE, "--pricing", pricing, "--max-ratio", 1.5)[0] == 0
    assert _cli("cost", BUNDLE, "--pricing", pricing, "--max-ratio", 0.5)[0] == 1
    code, output = _cli("cost", BUNDLE, "--pricing", pricing, "--max-ratio", 0)
    assert code == 2 and "positive" in output
    mixed = copy.deepcopy(_pricing())
    mixed["candidate"] = TOKENS
    pricing.write_text(json.dumps(mixed))
    # Different bases: no ratio, so any cost gate fails closed.
    assert _cli("cost", BUNDLE, "--pricing", pricing, "--max-ratio", 100)[0] == 1
    pricing.write_text(json.dumps(_pricing(currency="usd")))
    code, output = _cli("cost", BUNDLE, "--pricing", pricing)
    assert code == 2 and "ISO 4217" in output


def test_tampered_bundles_are_rejected(tmp_path):
    import shutil

    copy_dir = tmp_path / "bundle"
    shutil.copytree(BUNDLE, copy_dir)
    (copy_dir / "report.md").write_text("edited")
    with pytest.raises(ValueError):
        cost.estimate(copy_dir, _pricing())
