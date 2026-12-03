"""Typed deterministic task checks: normalized text, allowed values, numbers,
JSON fields and a bounded JSON Schema subset.

Checks never execute code, fetch references or retain the observed output.
JSON output is parsed strictly (duplicate keys, NaN and Infinity rejected,
bounded size and depth). A failed check records a short redacted reason that
names the rule, never output values.
"""

from __future__ import annotations

import json
import math
import operator
import sys
from collections.abc import Mapping
from typing import Any

from ..recipes import _json_value, _unique_json_object

KINDS = frozenset({"normalized_text", "one_of", "numeric", "json_field", "json_schema"})
MAX_OUTPUT_CHARS = 1_000_000
MAX_SCHEMA_DEPTH = 16
MAX_SCHEMA_BYTES = 65_536
JSON_TYPES = frozenset(
    {"string", "number", "integer", "boolean", "array", "object", "null"}
)
_SCHEMA_KEYWORDS = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "enum",
        "const",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "description",
        "title",
    }
)
_NORMALIZATIONS = frozenset({"strip", "casefold_whitespace"})
_BOUNDS = {
    "minimum": operator.lt,
    "maximum": operator.gt,
    "exclusiveMinimum": operator.le,
    "exclusiveMaximum": operator.ge,
}
_FIELDS = {
    "normalized_text": ({"expected"}, {"normalization"}),
    "one_of": ({"allowed"}, {"normalization"}),
    "numeric": ({"expected"}, {"abs_tol", "rel_tol", "path"}),
    "json_field": ({"path"}, {"equals", "type"}),
    "json_schema": ({"schema"}, set()),
}


def _reject_constant(value: str) -> None:
    raise ValueError("nonfinite JSON constant")


def _number(value: Any) -> bool:
    # Arbitrary-precision ints are finite; math.isfinite would overflow on them.
    if isinstance(value, bool):
        return False
    return isinstance(value, int) or (isinstance(value, float) and math.isfinite(value))


def _pointer(value: Any) -> tuple[str, ...]:
    """Parse an RFC 6901 JSON Pointer such as ``/answer/0/name``."""

    if not isinstance(value, str) or len(value) > 1024:
        raise ValueError("JSON field paths must be JSON Pointer strings")
    if value == "":
        return ()
    if not value.startswith("/"):
        raise ValueError("JSON Pointer paths start with /")
    parts = []
    for raw in value[1:].split("/"):
        if "~" in raw.replace("~0", "").replace("~1", ""):
            raise ValueError("JSON Pointer escapes are ~0 and ~1 only")
        parts.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(parts)


def _normalize(text: str, mode: str) -> str:
    stripped = text.strip()
    return (
        " ".join(stripped.split()).casefold()
        if mode == "casefold_whitespace"
        else stripped
    )


def _validate_keywords(schema: Mapping[str, Any]) -> None:
    unknown = set(schema) - _SCHEMA_KEYWORDS
    if unknown:
        raise ValueError(
            "json_schema supports only the documented keywords; unsupported: "
            + ", ".join(sorted(unknown))
        )
    kind = schema.get("type")
    kinds = [kind] if isinstance(kind, str) else kind
    if kind is not None and (
        not isinstance(kinds, list) or not kinds or set(kinds) - JSON_TYPES
    ):
        raise ValueError("json_schema type must name JSON types")
    if not isinstance(schema.get("additionalProperties", True), bool):
        raise ValueError("json_schema additionalProperties must be a boolean")
    required = schema.get("required", [])
    if not isinstance(required, list) or any(not isinstance(k, str) for k in required):
        raise ValueError("json_schema required must list property names")
    if "enum" in schema and (
        not isinstance(schema["enum"], list) or not schema["enum"]
    ):
        raise ValueError("json_schema enum must be a nonempty array")
    for key in _BOUNDS:
        if key in schema and not _number(schema[key]):
            raise ValueError(f"json_schema {key} must be a finite number")
    for key in ("minLength", "maxLength", "minItems", "maxItems"):
        value = schema.get(key, 0)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"json_schema {key} must be a nonnegative integer")


def _validate_schema(schema: Any, depth: int = 0) -> None:
    if depth > MAX_SCHEMA_DEPTH:
        raise ValueError("json_schema nesting is too deep")
    if not isinstance(schema, Mapping):
        raise ValueError("json_schema subschemas must be objects")
    _validate_keywords(schema)
    if "properties" in schema:
        if not isinstance(schema["properties"], Mapping):
            raise ValueError("json_schema properties must be an object")
        for child in schema["properties"].values():
            _validate_schema(child, depth + 1)
    if "items" in schema:
        _validate_schema(schema["items"], depth + 1)


def _plain(value: Any) -> Any:
    """Plain JSON values: recipes freeze arrays to tuples and objects to proxies."""

    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def validate_structured(item: Mapping[str, Any]) -> dict[str, Any]:
    """Validate one structured check definition; return its normalized form."""

    item = _plain(item)
    kind = item["kind"]
    required, optional = _FIELDS[kind]
    present = set(item) - {"id", "kind"}
    if not required <= present or present - required - optional:
        raise ValueError(
            f"{kind} requires {', '.join(sorted(required))}"
            + (f" and accepts {', '.join(sorted(optional))}" if optional else "")
        )
    check: dict[str, Any] = {"id": item["id"], "kind": kind}
    if kind in {"normalized_text", "one_of"}:
        mode = item.get("normalization", "casefold_whitespace")
        if mode not in _NORMALIZATIONS:
            raise ValueError("normalization must be strip or casefold_whitespace")
        check["normalization"] = mode
    if kind == "normalized_text":
        if not isinstance(item["expected"], str) or len(item["expected"]) > 65536:
            raise ValueError("normalized_text needs bounded expected text")
        check["expected"] = item["expected"]
    elif kind == "one_of":
        allowed = item["allowed"]
        if (
            not isinstance(allowed, list)
            or not 1 <= len(allowed) <= 100
            or any(not isinstance(v, str) or len(v) > 4096 for v in allowed)
        ):
            raise ValueError("one_of needs 1-100 allowed strings")
        check["allowed"] = list(allowed)
    elif kind == "numeric":
        check.update(_numeric(item))
    elif kind == "json_field":
        _pointer(item["path"])
        has = [key for key in ("equals", "type") if key in item]
        if len(has) != 1:
            raise ValueError("json_field needs exactly one of equals or type")
        if "type" in item and item["type"] not in JSON_TYPES:
            raise ValueError("json_field type must be a JSON type name")
        check["path"] = item["path"]
        check[has[0]] = _json_value(item[has[0]], path="task_check.equals")
    else:
        schema = _json_value(item["schema"], path="task_check.schema")
        if len(json.dumps(schema)) > MAX_SCHEMA_BYTES:
            raise ValueError("json_schema definition is too large")
        _validate_schema(schema)
        check["schema"] = schema
    return check


def _numeric(item: Mapping[str, Any]) -> dict[str, Any]:
    expected = item["expected"]
    abs_tol, rel_tol = item.get("abs_tol", 0), item.get("rel_tol", 0)
    if not _number(expected) or not _number(abs_tol) or not _number(rel_tol):
        raise ValueError("numeric expected and tolerances must be finite numbers")
    if abs_tol < 0 or rel_tol < 0:
        raise ValueError("numeric tolerances must be nonnegative")
    result: dict[str, Any] = {
        "expected": expected,
        "abs_tol": abs_tol,
        "rel_tol": rel_tol,
    }
    if "path" in item:
        _pointer(item["path"])
        result["path"] = item["path"]
    return result


def _parse_json(text: str) -> tuple[Any, str | None]:
    if len(text) > MAX_OUTPUT_CHARS:
        return None, "output exceeds the JSON size bound"
    try:
        value = json.loads(
            text, object_pairs_hook=_unique_json_object, parse_constant=_reject_constant
        )
        _json_value(value, path="task_check.output")
    except (ValueError, TypeError, RecursionError):
        return None, "output is not strict JSON"
    return value, None


def _resolve(value: Any, path: str) -> tuple[Any, bool]:
    for part in _pointer(path):
        if isinstance(value, Mapping) and part in value:
            value = value[part]
        elif (
            isinstance(value, list)
            and part.isdecimal()
            and (part == "0" or not part.startswith("0"))
            and int(part) < len(value)
        ):
            value = value[int(part)]
        else:
            return None, False
    return value, True


def _type_matches(value: Any, name: str) -> bool:
    if name == "null":
        return value is None
    if name == "boolean":
        return isinstance(value, bool)
    if name == "integer":
        return _number(value) and (isinstance(value, int) or value.is_integer())
    if name == "number":
        return _number(value)
    if name == "string":
        return isinstance(value, str)
    if name == "array":
        return isinstance(value, list)
    return isinstance(value, Mapping)


def _equal(left: Any, right: Any) -> bool:
    # JSON equality: booleans are never numbers, 1 == 1.0.
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if _number(left) and _number(right):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_equal, left, right))
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return set(left) == set(right) and all(_equal(left[k], right[k]) for k in left)
    return type(left) is type(right) and left == right


def _value_error(value: Any, schema: Mapping[str, Any]) -> str | None:
    kind = schema.get("type")
    if kind is not None:
        kinds = [kind] if isinstance(kind, str) else kind
        if not any(_type_matches(value, name) for name in kinds):
            return "type mismatch"
    if "const" in schema and not _equal(value, schema["const"]):
        return "const mismatch"
    if "enum" in schema and not any(_equal(value, item) for item in schema["enum"]):
        return "value not in enum"
    if _number(value):
        for key, violated in _BOUNDS.items():
            if key in schema and violated(value, schema[key]):
                return f"{key} violated"
    return None


def _size_error(value: Any, schema: Mapping[str, Any]) -> str | None:
    low, high, label = (
        ("minLength", "maxLength", "length out of range")
        if isinstance(value, str)
        else ("minItems", "maxItems", "item count out of range")
    )
    if len(value) < schema.get(low, 0) or (
        high in schema and len(value) > schema[high]
    ):
        return label
    return None


def _schema_error(value: Any, schema: Mapping[str, Any], where: str) -> str | None:
    error = _value_error(value, schema)
    if error is None and isinstance(value, (str, list)):
        error = _size_error(value, schema)
    if error is not None:
        return f"{where or '/'}: {error}"
    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            nested = _schema_error(item, schema["items"], f"{where}/{index}")
            if nested:
                return nested
    if isinstance(value, Mapping):
        return _object_error(value, schema, where)
    return None


def _object_error(
    value: Mapping[str, Any], schema: Mapping[str, Any], where: str
) -> str | None:
    properties = schema.get("properties", {})
    for name in schema.get("required", ()):
        if name not in value:
            return f"{where or '/'}: required property missing"
    if schema.get("additionalProperties", True) is False and set(value) - set(
        properties
    ):
        return f"{where or '/'}: unexpected property"
    for name, child in properties.items():
        if name in value:
            escaped = name.replace("~", "~0").replace("/", "~1")
            error = _schema_error(value[name], child, f"{where}/{escaped}")
            if error:
                return error
    return None


def _within(value: float, expected: float, abs_tol: float, rel_tol: float) -> bool:
    """Inclusive tolerance test that never overflows on arbitrary-size ints.

    Integer-only comparisons are exact. When a float is involved, a few ulps of
    slack keep boundaries inclusive despite binary rounding (42 - 41.9 > 0.1).
    """

    try:
        difference = abs(value - expected)
        tolerance = max(abs_tol, rel_tol * abs(expected)) if rel_tol else abs_tol
        if isinstance(value, float) or isinstance(expected, float):
            scale = max(abs(float(value)), abs(float(expected)), 1.0)
            tolerance += 8 * sys.float_info.epsilon * scale
        return bool(difference <= tolerance)
    except OverflowError:
        return False


def _numeric_reason(
    text: str, check: Mapping[str, Any], cache: dict[str, Any]
) -> str | None:
    if "path" in check:
        document, error = _parsed(text, cache)
        if error:
            return error
        value, found = _resolve(document, check["path"])
        if not found:
            return "numeric field is missing"
    else:
        stripped = text.strip()
        if not stripped or len(stripped) > 1024:
            return "output is not a single number"
        try:
            value = json.loads(stripped, parse_constant=_reject_constant)
        except (ValueError, RecursionError):
            return "output is not a single number"
    if not _number(value):
        return "value is not a finite number"
    close = _within(value, check["expected"], check["abs_tol"], check["rel_tol"])
    return None if close else "number outside tolerance"


def _parsed(text: str, cache: dict[str, Any]) -> tuple[Any, str | None]:
    if "json" not in cache:
        cache["json"] = _parse_json(text)
    result: tuple[Any, str | None] = cache["json"]
    return result


def structured_reason(
    text: str, check: Mapping[str, Any], cache: dict[str, Any] | None = None
) -> str | None:
    """Return ``None`` when the check passes, else a redacted failure reason.

    ``cache`` lets several checks on one output share a single JSON parse.
    """

    cache = {} if cache is None else cache

    kind = check["kind"]
    if kind == "normalized_text":
        mode = check["normalization"]
        same = _normalize(text, mode) == _normalize(check["expected"], mode)
        return None if same else "text differs after normalization"
    if kind == "one_of":
        mode = check["normalization"]
        allowed = {_normalize(value, mode) for value in check["allowed"]}
        return None if _normalize(text, mode) in allowed else "value is not allowed"
    if kind == "numeric":
        return _numeric_reason(text, check, cache)
    document, error = _parsed(text, cache)
    if error:
        return error
    if kind == "json_schema":
        return _schema_error(document, check["schema"], "")
    value, found = _resolve(document, check["path"])
    if not found:
        return "field is missing"
    if "type" in check:
        return None if _type_matches(value, check["type"]) else "field type mismatch"
    return None if _equal(value, check["equals"]) else "field value mismatch"
