"""Typed deterministic task checks (#247): definitions, evaluation and evidence."""

from __future__ import annotations

import hashlib
import json

import pytest
from metria_tests.test_endpoint_verify import servers  # noqa: F401

from metria.measurements import structured_checks as sc
from metria.measurements.task_checks import evaluate_checks, validate_checks

ORDER_SCHEMA = {
    "type": "object",
    "required": ["id", "items", "total"],
    "additionalProperties": False,
    "properties": {
        "id": {"type": "string", "minLength": 3, "maxLength": 12},
        "status": {"enum": ["open", "closed"]},
        "total": {"type": "number", "minimum": 0, "exclusiveMaximum": 1000},
        "items": {
            "type": "array",
            "minItems": 1,
            "maxItems": 3,
            "items": {
                "type": "object",
                "required": ["sku", "qty"],
                "properties": {
                    "sku": {"type": "string"},
                    "qty": {"type": "integer", "minimum": 1},
                    "gift": {"type": ["boolean", "null"]},
                },
            },
        },
    },
}


def _check(**fields):
    return validate_checks([{"id": "c", **fields}])[0]


def _reason(text, **fields):
    return sc.structured_reason(text, _check(**fields))


# --- normalized text and allowed values -------------------------------------


@pytest.mark.parametrize(
    ("text", "passes"),
    [("  Paris ", True), ("PARIS", True), ("pa  ris", False), ("Paris.", False)],
)
def test_normalized_text(text, passes):
    reason = _reason(text, kind="normalized_text", expected="paris")
    assert (reason is None) is passes
    if not passes:
        assert reason == "text differs after normalization"


def test_normalized_text_strip_mode_keeps_case():
    assert (
        _reason(
            " Paris ", kind="normalized_text", expected="Paris", normalization="strip"
        )
        is None
    )
    assert _reason(
        "paris", kind="normalized_text", expected="Paris", normalization="strip"
    )


@pytest.mark.parametrize(
    ("text", "passes"),
    [("Positive", True), (" negative\n", True), ("neutral", False), ("", False)],
)
def test_one_of(text, passes):
    reason = _reason(text, kind="one_of", allowed=["positive", "Negative"])
    assert (reason is None) is passes


# --- numeric ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "fields", "expected"),
    [
        ("42", {}, None),
        (" 42.0\n", {}, None),
        ("-0", {"expected": 0}, None),
        ("41.9", {"abs_tol": 0.1}, None),
        ("41.8", {"abs_tol": 0.1}, "number outside tolerance"),
        ("42.1", {"abs_tol": 0.1}, None),
        ("42.1000001", {"abs_tol": 0.1}, "number outside tolerance"),
        ("43", {"rel_tol": 0.025}, None),
        ("44", {"rel_tol": 0.025}, "number outside tolerance"),
        ("4.2e1", {}, None),
        ("forty-two", {}, "output is not a single number"),
        ("", {}, "output is not a single number"),
        ("42 apples", {}, "output is not a single number"),
        ("true", {}, "value is not a finite number"),
        ('"42"', {}, "value is not a finite number"),
        ("NaN", {}, "output is not a single number"),
        ("1e999", {}, "value is not a finite number"),
        ("9" * 400, {}, "number outside tolerance"),
        ("9" * 2000, {}, "output is not a single number"),
    ],
)
def test_numeric_from_text(text, fields, expected):
    assert _reason(text, kind="numeric", **{"expected": 42, **fields}) == expected


def test_numeric_huge_expected_and_values_do_not_overflow():
    check = _check(kind="numeric", expected=10**400, abs_tol=1)
    assert sc.structured_reason(str(10**400), check) is None
    assert sc.structured_reason("1.5", check) == "number outside tolerance"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"answer": {"value": 3.0}}', None),
        ('{"answer": {"value": "3"}}', "value is not a finite number"),
        ('{"answer": {}}', "numeric field is missing"),
        ("not json", "output is not strict JSON"),
    ],
)
def test_numeric_from_json_path(text, expected):
    assert _reason(text, kind="numeric", expected=3, path="/answer/value") == expected


# --- JSON fields ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "fields", "expected"),
    [
        ('{"a": [{"b": 1}]}', {"path": "/a/0/b", "equals": 1}, None),
        ('{"a": [{"b": 1.0}]}', {"path": "/a/0/b", "equals": 1}, None),
        (
            '{"a": [{"b": true}]}',
            {"path": "/a/0/b", "equals": 1},
            "field value mismatch",
        ),
        (
            '{"a": [{"b": 1}]}',
            {"path": "/a/0/b", "equals": True},
            "field value mismatch",
        ),
        ('{"a": [{"b": 1}]}', {"path": "/a/1/b", "equals": 1}, "field is missing"),
        ('{"a": [{"b": 1}]}', {"path": "/a/00/b", "equals": 1}, "field is missing"),
        ('{"a": [{"b": 1}]}', {"path": "/a/-/b", "equals": 1}, "field is missing"),
        ('{"a/b": {"~c": 2}}', {"path": "/a~1b/~0c", "equals": 2}, None),
        (
            '{"a": {"b": [1, {"c": null}]}}',
            {"path": "/a/b", "equals": [1, {"c": None}]},
            None,
        ),
        (
            '{"a": {"b": [1, {"c": 0}]}}',
            {"path": "/a/b", "equals": [1, {"c": None}]},
            "field value mismatch",
        ),
        ('{"a": 1}', {"path": "", "equals": {"a": 1}}, None),
        ('{"a": 1}', {"path": "/a", "type": "integer"}, None),
        ('{"a": 1.5}', {"path": "/a", "type": "integer"}, "field type mismatch"),
        ('{"a": 2.0}', {"path": "/a", "type": "integer"}, None),
        ('{"a": true}', {"path": "/a", "type": "number"}, "field type mismatch"),
        ('{"a": null}', {"path": "/a", "type": "null"}, None),
        (
            '{"a": 1, "a": 2}',
            {"path": "/a", "type": "integer"},
            "output is not strict JSON",
        ),
        ('{"a": NaN}', {"path": "/a", "type": "number"}, "output is not strict JSON"),
        ("[1, 2", {"path": "/0", "type": "integer"}, "output is not strict JSON"),
        ("", {"path": "/a", "type": "integer"}, "output is not strict JSON"),
    ],
)
def test_json_field(text, fields, expected):
    assert _reason(text, kind="json_field", **fields) == expected


def test_oversized_and_deep_output_fail_without_error(monkeypatch):
    monkeypatch.setattr(sc, "MAX_OUTPUT_CHARS", 10)
    assert _reason('{"a": 12345678}', kind="json_field", path="/a", type="integer") == (
        "output exceeds the JSON size bound"
    )
    monkeypatch.undo()
    deep = "[" * 5000 + "]" * 5000
    assert _reason(deep, kind="json_field", path="/0", type="array") == (
        "output is not strict JSON"
    )


# --- JSON Schema subset -------------------------------------------------------


GOOD_ORDER = {
    "id": "A-17",
    "status": "open",
    "total": 19.5,
    "items": [{"sku": "x", "qty": 2, "gift": None}],
}


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({}, None),
        ({"id": 17}, "/id: type mismatch"),
        ({"id": "A"}, "/id: length out of range"),
        ({"status": "lost"}, "/status: value not in enum"),
        ({"total": -1}, "/total: minimum violated"),
        ({"total": 1000}, "/total: exclusiveMaximum violated"),
        ({"items": []}, "/items: item count out of range"),
        ({"items": [{"sku": "x", "qty": 0}]}, "/items/0/qty: minimum violated"),
        ({"items": [{"sku": "x", "qty": 1.5}]}, "/items/0/qty: type mismatch"),
        ({"items": [{"sku": "x"}]}, "/items/0: required property missing"),
        (
            {"items": [{"sku": "x", "qty": 1, "gift": "yes"}]},
            "/items/0/gift: type mismatch",
        ),
        ({"extra": 1}, "/: unexpected property"),
    ],
)
def test_json_schema(change, expected):
    document = {**GOOD_ORDER, **change}
    assert (
        _reason(json.dumps(document), kind="json_schema", schema=ORDER_SCHEMA)
        == expected
    )


def test_json_schema_missing_required_and_root_type():
    missing = {key: value for key, value in GOOD_ORDER.items() if key != "total"}
    assert _reason(json.dumps(missing), kind="json_schema", schema=ORDER_SCHEMA) == (
        "/: required property missing"
    )
    assert _reason("[]", kind="json_schema", schema=ORDER_SCHEMA) == "/: type mismatch"
    assert _reason('"x"', kind="json_schema", schema={"const": "x"}) is None
    assert (
        _reason('"y"', kind="json_schema", schema={"const": "x"}) == "/: const mismatch"
    )


@pytest.mark.parametrize(
    "schema",
    [
        {"$ref": "http://example.com/s.json"},
        {"pattern": "^(a+)+$"},
        {"type": "decimal"},
        {"type": []},
        {"properties": []},
        {"items": "string"},
        {"additionalProperties": {"type": "string"}},
        {"required": "id"},
        {"enum": []},
        {"minimum": "0"},
        {"minLength": -1},
        {"maxItems": True},
    ],
)
def test_unsupported_or_malformed_schemas_are_rejected(schema):
    with pytest.raises(ValueError):
        _check(kind="json_schema", schema=schema)


def test_schema_depth_and_size_bounds():
    deep = {"type": "array"}
    for _ in range(sc.MAX_SCHEMA_DEPTH + 1):
        deep = {"items": deep}
    with pytest.raises(ValueError, match="too deep"):
        _check(kind="json_schema", schema=deep)
    large = {"enum": ["x" * 1000] * 70}
    with pytest.raises(ValueError, match="too large"):
        _check(kind="json_schema", schema=large)


# --- definition validation ----------------------------------------------------


@pytest.mark.parametrize(
    "fields",
    [
        {"kind": "normalized_text"},
        {"kind": "normalized_text", "expected": 3},
        {"kind": "normalized_text", "expected": "x", "normalization": "lower"},
        {"kind": "normalized_text", "expected": "x", "allowed": ["x"]},
        {"kind": "one_of", "allowed": []},
        {"kind": "one_of", "allowed": "x"},
        {"kind": "one_of", "allowed": ["x"] * 101},
        {"kind": "numeric", "expected": "1"},
        {"kind": "numeric", "expected": True},
        {"kind": "numeric", "expected": 1, "abs_tol": -1},
        {"kind": "numeric", "expected": 1, "rel_tol": float("inf")},
        {"kind": "numeric", "expected": float("nan")},
        {"kind": "numeric", "expected": 1, "path": "a"},
        {"kind": "json_field", "path": "/a"},
        {"kind": "json_field", "path": "/a", "equals": 1, "type": "integer"},
        {"kind": "json_field", "path": "/a", "type": "int"},
        {"kind": "json_field", "path": "/a~2", "type": "integer"},
        {"kind": "json_field", "path": "/a", "equals": float("nan")},
        {"kind": "json_schema"},
        {"kind": "basically_correct"},
        {"kind": "nonempty", "expected": "x"},
    ],
)
def test_invalid_definitions_are_rejected(fields):
    with pytest.raises(ValueError):
        _check(**fields)


def test_basic_check_definitions_and_digests_are_unchanged():
    checks = validate_checks(
        [
            {"id": "a", "kind": "nonempty"},
            {"id": "b", "kind": "exact_text", "expected": "x"},
            {"id": "c", "kind": "json_object", "required_keys": ["k"]},
        ]
    )
    assert checks == (
        {"id": "a", "kind": "nonempty"},
        {"id": "b", "kind": "exact_text", "expected": "x", "normalization": "strip"},
        {"id": "c", "kind": "json_object", "required_keys": ("k",)},
    )
    rows = evaluate_checks("", checks, prompt_id="p", prompt_sha256="0" * 64)
    assert all("reason" not in row for row in rows)
    # Existing workloads keep their identity: the digest is the canonical JSON.
    canonical = json.dumps(checks[0], sort_keys=True, separators=(",", ":"))
    assert (
        rows[0]["definition_sha256"] == hashlib.sha256(canonical.encode()).hexdigest()
    )


def test_rows_retain_redacted_reasons_and_parse_json_once(monkeypatch):
    calls = []
    original = sc._parse_json

    def counting(text):
        calls.append(text)
        return original(text)

    monkeypatch.setattr(sc, "_parse_json", counting)
    secret = '{"answer": "the secret", "n": 5}'
    checks = validate_checks(
        [
            {"id": "shape", "kind": "json_schema", "schema": {"required": ["answer"]}},
            {"id": "n", "kind": "numeric", "expected": 4, "path": "/n"},
            {"id": "answer", "kind": "json_field", "path": "/answer", "type": "string"},
        ]
    )
    rows = evaluate_checks(secret, checks, prompt_id="p", prompt_sha256="0" * 64)
    assert len(calls) == 1
    assert [row["passed"] for row in rows] == [True, False, True]
    assert rows[1]["reason"] == "number outside tolerance"
    assert "reason" not in rows[0]
    assert "secret" not in json.dumps(rows)


def test_pointer_must_be_a_string():
    with pytest.raises(ValueError, match="JSON Pointer"):
        _check(kind="json_field", path=5, type="integer")


def test_endpoint_report_shows_redacted_structured_failures(servers, tmp_path):  # noqa: F811
    from metria_tests.test_endpoint_verify import _verify

    from metria.policies import PolicyCriterion, VerificationPolicy
    from metria.preparation_endpoint import prepare_endpoint_recipe

    checks = [
        {"id": "label", "kind": "one_of", "allowed": ["OUT", "in"]},
        {"id": "text", "kind": "normalized_text", "expected": " Out "},
        {"id": "json", "kind": "json_field", "path": "/label", "type": "string"},
    ]
    prompts = [
        {"id": f"p{i}", "prompt": "ab" + "c" * i, "category": "cls", "checks": checks}
        for i in range(3)
    ]
    recipe = prepare_endpoint_recipe(
        model_id="served-model",
        tokenizer_dir=tmp_path / "tok",
        prompts=prompts,
        reference_url_env="REF_URL",
        candidate_url_env="CAND_URL",
        reference_key_env="REF_KEY",
        candidate_key_env="CAND_KEY",
        reference_declared={"kv_cache_dtype": "auto"},
        candidate_declared={"kv_cache_dtype": "fp8"},
        policy=VerificationPolicy(
            (PolicyCriterion("quality.candidate_pass_rate", "1", minimum=0.6),)
        ),
        max_tokens=3,
    )
    result = _verify(recipe, tmp_path / "out")
    manifest = result.manifest
    impact = next(
        a for a in manifest["analyses"] if a["name"] == "metria.verification_impact"
    )
    quality = impact["diagnostics"]["quality"]
    assert quality["candidate_passed"] == 12 and quality["check_count_per_role"] == 18
    failed = quality["failed_candidate_checks"]
    assert {row["check_id"] for row in failed} == {"json"}
    assert {row["reason"] for row in failed} == {"output is not strict JSON"}
    assert manifest["verdict"] == "PASS"
    report = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "(json_field; output is not strict JSON)" in report


def test_frozen_recipe_definitions_match_plain_ones():
    from types import MappingProxyType as Frozen

    plain = validate_checks(
        [{"id": "x", "kind": "json_field", "path": "/a", "equals": [1, {"b": [2]}]}]
    )
    frozen = validate_checks(
        (
            Frozen(
                {
                    "id": "x",
                    "kind": "json_field",
                    "path": "/a",
                    "equals": (1, Frozen({"b": (2,)})),
                }
            ),
        )
    )
    assert frozen == plain
    rows = [
        evaluate_checks(
            '{"a": [1, {"b": [2]}]}', checks, prompt_id="p", prompt_sha256="0" * 64
        )
        for checks in (plain, frozen)
    ]
    assert rows[0] == rows[1] and rows[0][0]["passed"]
