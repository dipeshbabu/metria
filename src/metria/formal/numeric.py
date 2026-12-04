"""Certified error bound for FP8 E4M3 quantization (#284, staged).

The certified primitive is per-tensor-scaled quantization to OCP FP8 E4M3
(``e4m3fn``: 1 sign, 4 exponent and 3 mantissa bits, bias 7, subnormals, no
infinities, NaN = ``S.1111.111``, largest finite 448) followed by
dequantization::

    code = quantize(x, s)      # round x / s to nearest, ties to even; saturate
    y    = dequantize(code, s) # value(code) * s

The reference semantics are **exact**: inputs are converted to rationals
without rounding, and the division by ``s`` is exact. No floating-point
arithmetic decides a result, so this is a statement about real numbers, not a
real-arithmetic proof mislabelled as a floating-point one.

**Theorem.** For every scale ``s > 0`` and every real ``x`` with
``|x| <= 448 s``::

    |dequantize(quantize(x, s), s) - x| <= max(|x| / 17, s / 1024)

The ``1/17`` term covers normal values and the ``s/1024`` term (half the
subnormal spacing) covers values near zero. Both are attained, so the bound
is tight. Exceptional inputs are outside the domain but are specified and
checked: NaN and infinities map to NaN, and finite inputs above
``448 s`` saturate to ``±448``.

**Evidence.**

1. ``certificate()`` lists every interval between adjacent representable
   magnitudes with its exact worst-case error. ``check_certificate()``
   re-derives the representable set from raw bit patterns, independently of
   the quantizer. It then checks coverage of ``[0, 448]``, the tie choice and
   the bound at each interval's critical point. Because the error is a tent
   peaking at the midpoint and the bound is non-decreasing, that one point
   suffices. Scale invariance (``err(x, s) = s * err(x / s, 1)``) holds
   because the division is exact.
2. ``exhaustive()`` compares the bound with the reference quantizer on every
   float16 bit pattern at several scales. This is independent, exhaustive
   small-domain evidence, never a substitute for the certificate.
3. Mutants (truncation, the FNUZ maximum of 240, flushed subnormals) must
   each produce an exact counterexample witness.

The result is about Metria's CPU reference semantics only. A native kernel
or engine qualifies only with matching code, build and arithmetic semantics,
for example a kernel that divides in float32 adds its own rounding error.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import math
import struct
from collections.abc import Iterator
from fractions import Fraction
from typing import Any

FORMAT = "fp8_e4m3fn"
VERSION = "1"
CERTIFICATE_SCHEMA = "metria.numeric_bound_certificate.v1"
REPORT_SCHEMA = "metria.numeric_bound_check.v1"
MAX_FINITE = Fraction(448)
MIN_NORMAL = Fraction(1, 64)
SUBNORMAL_STEP = Fraction(1, 512)
RELATIVE = Fraction(1, 17)
ABSOLUTE = Fraction(1, 1024)  # times the scale
NAN_CODE = 0x7F
MAX_CODE = 0x7E
VARIANTS = ("correct", "truncate", "fnuz_max", "flush_subnormals", "inf_saturates")
SCALES = ("1", "0.5", "0.0078125", "0.37", "3")


class NumericError(ValueError):
    """An argument is outside the specified primitive."""


def decode(code: int) -> Fraction | None:
    """The exact value of an 8-bit E4M3 code; ``None`` is NaN."""

    if not 0 <= code <= 0xFF:
        raise NumericError("an E4M3 code is one byte")
    sign = -1 if code & 0x80 else 1
    exponent, mantissa = (code >> 3) & 0xF, code & 0x7
    if exponent == 0xF and mantissa == 0x7:
        return None
    if exponent == 0:
        return sign * mantissa * SUBNORMAL_STEP
    return sign * (1 + Fraction(mantissa, 8)) * Fraction(2) ** (exponent - 7)


def _nearest_even(numerator: int, denominator: int, truncate: bool) -> int:
    """Round ``numerator / denominator`` (both positive) to an integer, ties to even."""

    whole, rest = divmod(numerator, denominator)
    if truncate:
        return whole
    twice = 2 * rest
    if twice > denominator or (twice == denominator and whole % 2):
        return whole + 1
    return whole


def _exact(value: Any, name: str) -> Fraction | None:
    """An exact rational, or ``None`` for NaN and infinities."""

    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise NumericError(f"{name} must be a number")
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return Fraction(value)


def _scale(s: Any) -> Fraction:
    scale = _exact(s, "scale")
    if scale is None or scale <= 0:
        raise NumericError("the scale must be finite and positive")
    return scale


def _magnitude_code(m: Fraction, variant: str) -> int:
    """The code of a non-negative magnitude; integer arithmetic only."""

    truncate = variant == "truncate"
    if variant == "fnuz_max" and m >= 240:
        return 0x77  # BUG: saturates at the E4M3 FNUZ maximum, 240
    if m >= MAX_FINITE:
        return MAX_CODE
    n, d = m.numerator, m.denominator
    if m < MIN_NORMAL:
        if variant == "flush_subnormals":
            return 0  # BUG: subnormal results flushed to zero
        return _nearest_even(512 * n, d, truncate)  # 8 is exactly the smallest normal
    exponent = n.bit_length() - d.bit_length()  # floor(log2 m) or one more
    if (n << max(-exponent, 0)) < (d << max(exponent, 0)):
        exponent -= 1
    # mantissa = (m / 2**exponent - 1) * 8, rounded
    scaled_n, scaled_d = 8 * n << max(-exponent, 0), d << max(exponent, 0)
    mantissa = _nearest_even(scaled_n - 8 * scaled_d, scaled_d, truncate)
    if mantissa == 8:
        exponent, mantissa = exponent + 1, 0
    return min(((exponent + 7) << 3) | mantissa, MAX_CODE)


def quantize(x: Any, s: Any = 1, variant: str = "correct") -> int:
    """Quantize ``x / s`` to an E4M3 code (exact division, RNE, saturating)."""

    if variant not in VARIANTS:
        raise NumericError(f"variant must be one of {', '.join(VARIANTS)}")
    scale = _scale(s)
    value = _exact(x, "x")
    if value is None:
        if variant == "inf_saturates" and isinstance(x, float) and math.isinf(x):
            return MAX_CODE | (0x80 if x < 0 else 0)  # BUG: infinity becomes ±448
        return NAN_CODE
    sign = 0x80 if value < 0 else 0
    return sign | _magnitude_code(abs(value) / scale, variant)


def dequantize(code: int, s: Any = 1) -> Fraction | None:
    value = decode(code)
    return None if value is None else value * _scale(s)


def bound(x: Fraction, s: Fraction = Fraction(1)) -> Fraction:
    return max(abs(x) * RELATIVE, s * ABSOLUTE)


def error(x: Any, s: Any = 1, variant: str = "correct") -> Fraction | None:
    value = _exact(x, "x")
    restored = dequantize(quantize(x, s, variant), s)
    if value is None or restored is None:
        return None
    return abs(restored - value)


# --- certificate ------------------------------------------------------------------


def _magnitudes() -> list[Fraction]:
    values = {decode(code) for code in range(0x80)}
    return sorted(v for v in values if v is not None)


def certificate() -> dict[str, Any]:
    """Every interval between adjacent magnitudes, with its exact worst case."""

    rows = []
    points = _magnitudes()
    for low, high in zip(points, points[1:], strict=False):
        middle = (low + high) / 2
        tie = quantize(middle)
        rows.append(
            {
                "low": str(low),
                "high": str(high),
                "tie_to": str(decode(tie)),
                "max_error": str((high - low) / 2),
                "bound_at_midpoint": str(bound(middle)),
            }
        )
    return {
        "schema": CERTIFICATE_SCHEMA,
        "version": VERSION,
        "format": {
            "name": FORMAT,
            "exponent_bits": 4,
            "mantissa_bits": 3,
            "bias": 7,
            "max_finite": str(MAX_FINITE),
            "min_normal": str(MIN_NORMAL),
            "subnormal_step": str(SUBNORMAL_STEP),
            "nan": "S.1111.111",
            "infinities": "none",
            "rounding": "nearest, ties to even",
            "overflow": "saturate to ±448",
        },
        "semantics": "exact rationals; division by the scale is exact",
        "domain": "s > 0 finite; real x with |x| <= 448 s",
        "bound": {
            "statement": "|dequantize(quantize(x, s), s) - x| <= max(|x| * relative, s * absolute)",
            "relative": str(RELATIVE),
            "absolute": str(ABSOLUTE),
        },
        "lemmas": [
            "scale invariance: quantize(x, s) = quantize(x / s, 1), so err(x, s) = s * err(x / s, 1)",
            "symmetry: quantize(-x) = quantize(x) with the sign bit set",
            "on [low, high] the error is (x - low) up to the midpoint and (high - x) after it, "
            "so it peaks at the midpoint; the bound is non-decreasing in |x|, so the midpoint "
            "check is sufficient",
        ],
        "intervals": rows,
        "exceptional": {
            "nan": "NaN code",
            "+inf": "NaN code",
            "-inf": "NaN code",
            "|x| > 448 s": "saturates to ±448 (outside the certified domain)",
        },
    }


def _bit_magnitudes() -> list[Fraction]:
    """Magnitudes re-derived from bit fields, independently of ``decode``."""

    found = []
    for exponent in range(16):
        for mantissa in range(8):
            if exponent == 15 and mantissa == 7:
                continue  # NaN
            if exponent == 0:
                found.append(Fraction(mantissa, 512))
            else:
                found.append(Fraction(8 + mantissa, 8) * Fraction(2) ** (exponent - 7))
    return sorted(set(found))


def check_certificate(value: dict[str, Any]) -> list[str]:
    """Independently verify a certificate; returns problems (empty when valid)."""

    problems: list[str] = []
    if value.get("schema") != CERTIFICATE_SCHEMA:
        return ["unknown certificate schema"]
    relative = Fraction(value["bound"]["relative"])
    absolute = Fraction(value["bound"]["absolute"])
    points = _bit_magnitudes()
    rows = value["intervals"]
    expected = list(zip(points, points[1:], strict=False))
    if [(Fraction(r["low"]), Fraction(r["high"])) for r in rows] != expected:
        return ["intervals do not tile [0, 448] between adjacent representable values"]
    for index, row in enumerate(rows):
        low, high = Fraction(row["low"]), Fraction(row["high"])
        middle = (low + high) / 2
        claimed = Fraction(row["max_error"])
        if claimed != (high - low) / 2:
            problems.append(f"interval {index}: worst-case error is misstated")
        tie = Fraction(row["tie_to"])
        mantissa_even = _even(low if tie == low else high)
        if tie not in (low, high) or not mantissa_even:
            problems.append(f"interval {index}: the tie does not go to the even code")
        if claimed > max(middle * relative, absolute):
            problems.append(f"interval {index}: error {claimed} exceeds the bound")
    if points[-1] != MAX_FINITE:
        problems.append("the largest finite value is not 448")
    return problems


def _even(magnitude: Fraction) -> bool:
    """Whether a magnitude's code has an even mantissa (from bit fields)."""

    for exponent in range(16):
        for mantissa in range(8):
            if exponent == 0:
                value = Fraction(mantissa, 512)
            else:
                value = Fraction(8 + mantissa, 8) * Fraction(2) ** (exponent - 7)
            if value == magnitude and not (exponent == 15 and mantissa == 7):
                return mantissa % 2 == 0 or (exponent == 0 and mantissa == 0)
    return False


# --- exhaustive small-domain evidence and mutants --------------------------------


def _float16_values() -> Iterator[float]:
    for bits in range(1 << 16):
        yield struct.unpack("<e", bits.to_bytes(2, "little"))[0]


def exhaustive(variant: str = "correct") -> dict[str, Any]:
    """Every float16 input at each scale: exceptional mapping, saturation, bound."""

    return copy.deepcopy(_exhaustive(variant))


@functools.lru_cache(maxsize=len(VARIANTS))
def _exhaustive(variant: str) -> dict[str, Any]:

    checked = saturated = exceptional = 0
    worst = Fraction(0)
    violations: list[dict[str, str]] = []
    for scale_text in SCALES:
        scale = (
            Fraction(float(scale_text)) if "." in scale_text else Fraction(scale_text)
        )
        for x in _float16_values():
            code = quantize(x, scale, variant)
            if not math.isfinite(x):
                exceptional += 1
                if code & 0x7F != NAN_CODE:
                    violations.append(
                        {"x": repr(x), "s": scale_text, "problem": "not NaN"}
                    )
                continue
            value = Fraction(x)
            if abs(value) > MAX_FINITE * scale:
                saturated += 1
                if code & 0x7F != MAX_CODE:
                    violations.append(
                        {"x": repr(x), "s": scale_text, "problem": "not saturated"}
                    )
                continue
            checked += 1
            restored = dequantize(code, scale)
            assert restored is not None
            ratio = abs(restored - value) / bound(value, scale)
            worst = max(worst, ratio)
            if ratio > 1 and len(violations) < 5:
                violations.append(
                    {"x": repr(x), "s": scale_text, "problem": f"error/bound {ratio}"}
                )
    return {
        "variant": variant,
        "inputs": "all 65536 float16 bit patterns",
        "scales": list(SCALES),
        "in_domain": checked,
        "saturated": saturated,
        "exceptional": exceptional,
        "max_error_over_bound": str(worst),
        "violations": violations,
    }


def _candidates() -> Iterator[Fraction]:
    tiny = Fraction(1, 1 << 20)
    points = _magnitudes()
    for low, high in zip(points, points[1:], strict=False):
        yield from (high, high - tiny * low if low else high - tiny, (low + high) / 2)


def _exceptional(variant: str) -> dict[str, str] | None:
    """NaN and infinities must map to NaN; beyond 448 s must saturate."""

    for x in (math.nan, math.inf, -math.inf):
        code = quantize(x, 1, variant)
        if code & 0x7F != NAN_CODE:
            return {
                "x": repr(x),
                "s": "1",
                "code": f"0x{code:02x}",
                "problem": "not NaN",
            }
    for x in (449.0, -1e30):
        code = quantize(x, 1, variant)
        if code & 0x7F != MAX_CODE:
            return {
                "x": repr(x),
                "s": "1",
                "code": f"0x{code:02x}",
                "problem": "not saturated",
            }
    return None


def witness(variant: str) -> dict[str, str] | None:
    """The first input that breaks the bound or the exceptional mapping."""

    for x in _candidates():
        found = error(x, 1, variant)
        if found is not None and found > bound(x):
            return {
                "x": str(x),
                "s": "1",
                "code": f"0x{quantize(x, 1, variant):02x}",
                "dequantized": str(dequantize(quantize(x, 1, variant))),
                "error": str(found),
                "bound": str(bound(x)),
            }
    return _exceptional(variant)


# --- formal documents -------------------------------------------------------------


def _sha(value: Any) -> str:
    from .contracts import canonical_json

    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def documents(
    cert: dict[str, Any], mutant: str = "correct"
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Obligation and result for the bound over the real domain.

    The correct primitive is PROVED (theorem strength) with an independently
    checked certificate. A mutant yields a COUNTEREXAMPLE with its witness,
    and an invalid certificate yields UNKNOWN, never a proof.
    """

    from .contracts import obligation_digest, validate_obligation, validate_result

    duty = validate_obligation(
        {
            "schema": "metria.formal_obligation.v1",
            "obligation_id": f"numeric.{FORMAT.replace('_', '-')}.error-bound.{mutant.replace('_', '-')}",
            "property_id": "numeric.quantization_error_bound",
            "property_version": VERSION,
            "subject": {
                "scope": "model",
                "ref": f"metria.formal.numeric {FORMAT} quantize/dequantize ({mutant}), "
                "exact rational reference semantics",
            },
            "spec_sha256": hashlib.sha256(
                cert["bound"]["statement"].encode()
            ).hexdigest(),
            "assumptions": [
                {"id": "exact-division", "statement": "x / s is computed exactly."},
                {
                    "id": "finite-scale",
                    "statement": "The scale is finite and positive.",
                },
                {
                    "id": "in-domain",
                    "statement": "|x| <= 448 s; larger inputs saturate.",
                },
            ],
            "domain": {"kind": "unbounded", "description": cert["domain"]},
        }
    )
    found = witness(mutant)
    problems = check_certificate(cert)
    if found is not None:
        status, strength, trust = "COUNTEREXAMPLE", "none", "trusted_solver"
    elif problems:
        status, strength, trust = "UNKNOWN", "none", "unchecked"
    else:
        status, strength, trust = "PROVED", "theorem", "checked_certificate"
    result: dict[str, Any] = {
        "schema": "metria.formal_result.v1",
        "obligation_id": duty["obligation_id"],
        "obligation_sha256": obligation_digest(duty),
        "status": status,
        "strength": strength,
        "scope": "model",
        "backend": {"name": "metria-exact-interval-certificate", "version": VERSION},
        "trust": trust,
        "evidence_sha256": _sha(cert),
        "assumption_witness": {
            "status": "justified",
            "justification": "x = 0 with s = 1 satisfies every assumption.",
        },
    }
    if found is not None:
        result["counterexample_sha256"] = _sha(found)
    return duty, validate_result(result)


def native_comparison() -> dict[str, Any]:
    """Compare with PyTorch's CPU float8_e4m3fn cast on in-domain float16 inputs.

    Empirical only. PyTorch maps overflow to NaN rather than saturating, so
    out-of-domain inputs are not compared. When PyTorch is unavailable the
    comparison reports that instead of passing.
    """

    try:
        import torch
    except ImportError:
        return {"status": "unavailable", "reason": "PyTorch is not installed"}
    if not hasattr(torch, "float8_e4m3fn"):  # pragma: no cover - old PyTorch
        return {"status": "unavailable", "reason": "PyTorch lacks float8_e4m3fn"}
    inputs = [x for x in _float16_values() if math.isfinite(x) and abs(x) <= 448]
    tensor = torch.tensor(inputs, dtype=torch.float32)
    codes = tensor.to(torch.float8_e4m3fn).view(torch.uint8).tolist()
    mismatches = [
        {"x": repr(x), "metria": f"0x{quantize(x):02x}", "torch": f"0x{code:02x}"}
        for x, code in zip(inputs, codes, strict=True)
        if quantize(x) != code and not (x == 0 and code in (0, 0x80))
    ]
    return {
        "status": "agrees" if not mismatches else "disagrees",
        "torch": str(torch.__version__),
        "compared": len(inputs),
        "mismatches": mismatches[:10],
    }
