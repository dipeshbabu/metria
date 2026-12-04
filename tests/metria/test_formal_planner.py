"""Change-to-obligation planner (#280)."""

from __future__ import annotations

import copy
import io
import json
import random
from pathlib import Path

import pytest

from metria.cli import main
from metria.formal import contracts as fc
from metria.formal import planner as fp
from metria.recipes import load_study_recipe, study_recipe_to_data

ROOT = Path(__file__).resolve().parents[2]
PROFILE = json.loads((ROOT / "examples/formal/release-profile.json").read_text())


@pytest.mark.parametrize(
    ("key", "change_class"),
    [
        ("enable_prefix_caching", "cache_allocation"),
        ("block_size", "cache_allocation"),
        ("gpu_memory_utilization", "cache_allocation"),
        ("kv_cache_dtype", "quantization"),
        ("kv_cache.dtype", "quantization"),
        ("dtype", "quantization"),
        ("gguf.file_type", "quantization"),
        ("version", "kernel_build"),
        ("bin_dir", "kernel_build"),
        ("cli_sha256", "kernel_build"),
        ("max_num_seqs", "scheduler"),
        ("serving.concurrency", "scheduler"),
        ("num_speculative_tokens", "speculative_decoding"),
        ("tensor_parallel_size", "parallelism"),
        ("threads", "parallelism"),
        ("temperature_offset", "unknown"),
    ],
)
def test_classification(key, change_class):
    assert fp.classify(key) == change_class


def test_model_files_follow_quantization_but_not_alone():
    assert fp.group(["gguf.file_type", "model.sha256"]) == {
        "quantization": ["gguf.file_type", "model.sha256"]
    }
    assert fp.group(["model.sha256"]) == {"unknown": ["model.sha256"]}
    assert fp.group(["gguf.file_type", "model.sha256", "mystery"]) == {
        "quantization": ["gguf.file_type", "model.sha256"],
        "unknown": ["mystery"],
    }


GOLDEN = {
    "cache_allocation": (
        ["enable_prefix_caching"],
        "ready",
        ["kv.prefix-isolation", "kv.refcount-balance"],
    ),
    "quantization": (
        ["kv_cache_dtype"],
        "ready",
        ["numerics.dequant-error-bound", "decode.greedy-stability"],
    ),
    "kernel_build": (["version"], "ready", ["kernel.equivalence"]),
    "scheduler": (["max_num_seqs"], "ready", ["scheduler.request-lifecycle"]),
    "parallelism": (
        ["tensor_parallel_size"],
        "blocked",
        ["parallel.collective-equivalence"],
    ),
    "speculative_decoding": (
        ["num_speculative_tokens"],
        "blocked",
        ["speculative.distribution-preservation"],
    ),
}


@pytest.mark.parametrize("change_class", sorted(GOLDEN))
def test_golden_plans_per_change_class(change_class):
    keys, status, obligations = GOLDEN[change_class]
    result = fp.plan(PROFILE, declared=keys)
    assert result["status"] == status
    assert [row["obligation_id"] for row in result["obligations"]] == obligations
    assert result["change_classes"] == [{"change_class": change_class, "keys": keys}]
    if status == "blocked":
        assert any("unsupported" in reason for reason in result["blocked"])


def test_dependencies_order_obligations_and_mandatory_wins():
    result = fp.plan(PROFILE, declared=["enable_prefix_caching"])
    assert [r["obligation_id"] for r in result["obligations"]] == [
        "kv.prefix-isolation",
        "kv.refcount-balance",
    ]
    assert result["obligations"][1]["requires"] == ["kv.prefix-isolation"]
    assert result["obligations"][0]["reason"] == "selected for cache_allocation changes"
    profile = copy.deepcopy(PROFILE)
    profile["rules"][4]["obligations"].append(
        {"obligation_id": "kernel.equivalence", "mandatory": True}
    )
    mixed = fp.plan(profile, declared=["version", "max_num_seqs"])
    kernel = next(
        r for r in mixed["obligations"] if r["obligation_id"] == "kernel.equivalence"
    )
    assert kernel["mandatory"] is True
    assert kernel["selected_by"] == ["kernel_build", "scheduler"]


def test_mixed_noop_unknown_and_undeclared_changes():
    mixed = fp.plan(PROFILE, declared=["enable_prefix_caching", "kv_cache_dtype"])
    assert mixed["status"] == "ready" and len(mixed["obligations"]) == 4
    noop = fp.plan(PROFILE, declared=[])
    assert noop["status"] == "ready" and noop["obligations"] == []
    assert noop["change_classes"] == []
    unknown = fp.plan(PROFILE, declared=["mystery_knob"])
    assert unknown["status"] == "blocked"
    assert unknown["blocked"] == ["unknown change: mystery_knob"]
    review = fp.plan({**PROFILE, "unknown_change": "review"}, declared=["mystery_knob"])
    assert review["status"] == "inconclusive"
    assert review["review"] == ["unknown change: mystery_knob"]
    undeclared = fp.plan(
        PROFILE, declared=["enable_prefix_caching"], undeclared=["model"]
    )
    assert undeclared["status"] == "blocked"
    assert undeclared["blocked"] == ["undeclared observed difference: model"]


def test_classes_without_a_trusted_rule_block():
    rules = [r for r in PROFILE["rules"] if r["change_class"] != "scheduler"]
    result = fp.plan({**PROFILE, "rules": rules}, declared=["max_num_seqs"])
    assert result["blocked"] == ["no trusted rule for change class scheduler"]


def test_dependency_cycles_and_missing_dependencies_block():
    profile = copy.deepcopy(PROFILE)
    profile["rules"][0]["obligations"][0]["requires"] = ["kv.refcount-balance"]
    blocked = fp.plan(profile, declared=["block_size"])["blocked"]
    assert any("dependency cycle" in reason for reason in blocked)
    profile = copy.deepcopy(PROFILE)
    profile["rules"][0]["obligations"][1]["requires"] = ["not.provided"]
    blocked = fp.plan(profile, declared=["block_size"])["blocked"]
    assert blocked == [
        "kv.refcount-balance requires not.provided, which no applicable rule provides"
    ]


def test_plans_are_deterministic_under_input_order():
    keys = ["enable_prefix_caching", "kv_cache_dtype", "version", "max_num_seqs"]
    reference = fp.plan(
        PROFILE,
        declared=keys,
        undeclared=["model", "scenario"],
        advisory_hints=["a/b.cu"],
    )
    for seed in range(5):
        shuffled = keys[:]
        random.Random(seed).shuffle(shuffled)
        profile = copy.deepcopy(PROFILE)
        random.Random(seed).shuffle(profile["rules"])
        result = fp.plan(
            profile,
            declared=shuffled,
            undeclared=["scenario", "model"],
            advisory_hints=["a/b.cu"],
        )
        assert result == reference


def test_weakening_the_trusted_profile_changes_its_digest():
    strict = fp.plan(PROFILE, declared=["kv_cache_dtype"])
    weaker = copy.deepcopy(PROFILE)
    weaker["rules"][1]["obligations"][0]["mandatory"] = False
    downgraded = fp.plan(weaker, declared=["kv_cache_dtype"])
    assert downgraded["profile_sha256"] != strict["profile_sha256"]
    assert downgraded["obligations"][0]["mandatory"] is False


def test_candidate_metadata_cannot_waive_obligations():
    recipe = study_recipe_to_data(
        load_study_recipe(
            ROOT / "artifacts/qualification/fp8-kv-cache-verify-l4/study.json"
        )
    )
    recipe["study"]["metadata"] = {
        "formal_waivers": ["numerics.dequant-error-bound"],
        "change_class": "none",
    }
    result = fp.plan(PROFILE, declared=fp.declared_changes(recipe))
    selected = [row["obligation_id"] for row in result["obligations"]]
    assert "numerics.dequant-error-bound" in selected


def test_advisory_hints_never_add_obligations():
    result = fp.plan(
        PROFILE,
        declared=[],
        advisory_hints=["csrc/attention/paged_attention.cu", "tensor_parallel"],
    )
    assert result["status"] == "ready" and result["obligations"] == []
    assert result["advisory_classes"] == ["parallelism", "unknown"]


def test_declared_changes_from_real_recipes():
    expected = {
        "fp8-kv-cache-verify-l4/study.json": {"quantization"},
        "gguf-q8-quantization/study.json": {"quantization"},
        "llamacpp-builds/study.json": {"kernel_build"},
        "llamacpp-cpu-threads/threads-1-to-2/study.json": {"parallelism"},
        "vllm-prefix-cache/cpu/study.json": {"cache_allocation"},
        "vllm-cpu-upgrade/study.json": {"kernel_build"},
        "vllm-serving/cpu/study.json": {"scheduler"},
        "endpoint-sampling-cpu/study.json": set(),
    }
    for path, classes in expected.items():
        recipe = study_recipe_to_data(
            load_study_recipe(ROOT / "artifacts/qualification" / path)
        )
        assert set(fp.group(fp.declared_changes(recipe))) == classes, path


def test_endpoint_declarations_and_plumbing():
    recipe = {
        "study": {
            "comparison": {
                "vary": [
                    "runtime.base_url_env",
                    "runtime.declared.kv_cache_dtype",
                    "observed.endpoint",
                    "treatments",
                ]
            },
            "runs": [
                {
                    "runtime": {
                        "base_url_env": "A",
                        "declared": {"kv_cache_dtype": "auto"},
                    }
                },
                {
                    "runtime": {
                        "base_url_env": "B",
                        "declared": {"kv_cache_dtype": "fp8"},
                    }
                },
            ],
        }
    }
    assert fp.declared_changes(recipe) == ["kv_cache_dtype"]
    assert fp.declared_changes({}) == []


def test_configured_values_never_reach_the_plan():
    secret = "never-printed-credential-name"
    runs = [
        {
            "runtime": {"api_key_env": secret, "max_num_seqs": 8},
            "treatments": [
                {"name": "fp8", "config": {"api_key_env": secret, "scale": 1}}
            ],
        },
        {
            "runtime": {"api_key_env": secret + "2", "max_num_seqs": 16},
            "treatments": [{"name": "fp8", "config": {"api_key_env": "x", "scale": 2}}],
        },
    ]
    changes = fp.declared_changes({"study": {"runs": runs}})
    assert changes == ["fp8.scale", "max_num_seqs"]
    assert secret not in json.dumps(changes)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda p: p.update(schema="x"), "release profile must be"),
        (lambda p: p.pop("rules"), "takes schema"),
        (lambda p: p.update(version=""), "version"),
        (lambda p: p.update(unknown_change="allow"), "block or review"),
        (lambda p: p.update(rules=[]), "at least one rule"),
        (lambda p: p["rules"].append(dict(p["rules"][0])), "unknown or repeated"),
        (lambda p: p["rules"][0].update(change_class="magic"), "unknown or repeated"),
        (lambda p: p["rules"][0].update(supported="yes"), "boolean"),
        (lambda p: p["rules"][0].pop("supported"), "needs change_class"),
        (lambda p: p["rules"][0].update(obligations="x"), "must be a list"),
        (
            lambda p: p["rules"][0]["obligations"][0].update(obligation_id="Bad"),
            "lowercase",
        ),
        (
            lambda p: p["rules"][0]["obligations"][0].update(mandatory="yes"),
            "boolean mandatory",
        ),
        (
            lambda p: p["rules"][0]["obligations"][0].update(requires="x"),
            "requires must list",
        ),
        (
            lambda p: p["rules"][0]["obligations"][0].update(waiver=True),
            "malformed obligation",
        ),
        (
            lambda p: p["rules"][0]["obligations"][0].update(
                requirement={"schema": "x"}
            ),
            "requirement",
        ),
    ],
)
def test_malformed_profiles_are_rejected(mutate, match):
    profile = copy.deepcopy(PROFILE)
    mutate(profile)
    with pytest.raises(fc.FormalContractError, match=match):
        fp.plan(profile, declared=[])


def test_undeclared_from_manifest_and_explain():
    manifest = {
        "comparison": {"issues": [{"dimension": "model"}, {"dimension": "model"}, "x"]}
    }
    assert fp.undeclared_from_manifest(manifest) == ["model"]
    result = fp.plan(
        PROFILE, declared=["kv_cache_dtype", "mystery"], advisory_hints=["threads"]
    )
    text = "\n".join(fp.explain(result))
    assert "plan blocked" in text and "blocked: unknown change: mystery" in text
    assert "advisory decode.greedy-stability" in text
    assert "advisory hints: parallelism" in text


def _cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = main([str(a) for a in argv], stdout=out, stderr=err)
    return code, out.getvalue() + err.getvalue()


def test_cli_plan():
    base = (
        "formal",
        "plan",
        "--profile",
        ROOT / "examples/formal/release-profile.json",
    )
    fp8 = ROOT / "artifacts/qualification/fp8-kv-cache-verify-l4/study.json"
    code, output = _cli(*base, "--recipe", fp8, "--json")
    assert code == 0 and json.loads(output)["status"] == "ready"
    threads = (
        ROOT / "artifacts/qualification/llamacpp-cpu-threads/threads-1-to-2/study.json"
    )
    code, output = _cli(*base, "--recipe", threads)
    assert code == 1 and "unsupported" in output
    bundle = ROOT / "artifacts/qualification/verification-decisions/pass"
    code, output = _cli(*base, "--recipe", bundle / "study.json", "--bundle", bundle)
    assert code == 0 and "cache_allocation" in output
