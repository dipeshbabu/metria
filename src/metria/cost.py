"""Explicit cost estimates from measured evidence (``metria cost``).

Prices are never invented: a ``metria.pricing.v1`` file states, for each role,
how the deployment is billed, in one currency, with a source, a date and
whether the figure is an estimate or an observed bill. Costs are computed only
from what the bundle measured for the measured (non-warmup) requests:

* ``gpu_hour``: ``price x gpus x request seconds / 3600``. Requests were sent
  one at a time, so this is a **single-stream upper bound**: a batching server
  shares the GPU across concurrent requests and costs less per token.
* ``per_million_tokens``: ``(prompt tokens x input + output tokens x output)
  / 1e6``, from native token counts.

Derived figures (cost per million output tokens, per passed task check) are
withheld, not estimated, when a denominator is zero or evidence is missing.
Mixed currencies are an error; mixing an estimate with an observed bill is
allowed but labelled.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any, TextIO

SCHEMA = "metria.cost.v1"
PRICING_SCHEMA = "metria.pricing.v1"
KINDS = ("estimate", "observed_bill")
UNITS = ("gpu_hour", "per_million_tokens")
_CURRENCY = re.compile(r"[A-Z]{3}")
_TRAJECTORY = "kv_fidelity.decode_time_trajectory"
_GPU_BASIS = "single_stream_upper_bound"


class CostError(ValueError):
    """The pricing file or its use with this bundle is invalid."""


def _price(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise CostError(f"{label} must be a finite nonnegative number")
    return float(value)


def _role_price(value: Any, role: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise CostError(f"pricing.{role} must be an object")
    unit = value.get("unit")
    if unit == "gpu_hour":
        if set(value) != {"unit", "price", "gpus"}:
            raise CostError(f"pricing.{role} gpu_hour takes exactly price and gpus")
        gpus = value["gpus"]
        if isinstance(gpus, bool) or not isinstance(gpus, int) or not 1 <= gpus <= 1024:
            raise CostError(f"pricing.{role}.gpus must be an integer from 1 to 1024")
        return {
            "unit": unit,
            "price": _price(value["price"], f"pricing.{role}.price"),
            "gpus": gpus,
        }
    if unit == "per_million_tokens":
        if set(value) != {"unit", "input", "output"}:
            raise CostError(
                f"pricing.{role} per_million_tokens takes exactly input and output"
            )
        return {
            "unit": unit,
            "input": _price(value["input"], f"pricing.{role}.input"),
            "output": _price(value["output"], f"pricing.{role}.output"),
        }
    raise CostError(f"pricing.{role}.unit must be one of {', '.join(UNITS)}")


def validate_pricing(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping) or value.get("schema") != PRICING_SCHEMA:
        raise CostError(f"pricing must be a {PRICING_SCHEMA} object")
    allowed = {
        "schema",
        "currency",
        "source",
        "as_of",
        "kind",
        "reference",
        "candidate",
    }
    if set(value) != allowed:
        raise CostError("pricing needs exactly: " + ", ".join(sorted(allowed)))
    currency = value["currency"]
    if not isinstance(currency, str) or not _CURRENCY.fullmatch(currency):
        raise CostError("pricing.currency must be an ISO 4217 code such as USD")
    source = value["source"]
    if not isinstance(source, str) or not source.strip() or len(source) > 500:
        raise CostError("pricing.source must name where the prices come from")
    try:
        as_of = date.fromisoformat(value["as_of"]).isoformat()
    except (TypeError, ValueError):
        raise CostError("pricing.as_of must be an ISO date (YYYY-MM-DD)") from None
    if value["kind"] not in KINDS:
        raise CostError(f"pricing.kind must be one of {', '.join(KINDS)}")
    return {
        "currency": currency,
        "source": source.strip(),
        "as_of": as_of,
        "kind": value["kind"],
        "reference": _role_price(value["reference"], "reference"),
        "candidate": _role_price(value["candidate"], "candidate"),
    }


def _usage(record: Mapping[str, Any]) -> dict[str, Any] | None:
    """Per measured request: seconds, prompt and output tokens, in order."""

    measurements = (record.get("evidence") or {}).get("measurements") or {}
    capture = measurements.get(_TRAJECTORY)
    if not isinstance(capture, Mapping):
        return None
    workload = capture.get("workload")
    prompts = capture.get("prompts")
    if not isinstance(workload, Mapping) or not isinstance(prompts, Sequence):
        return None
    samples = [
        row
        for row in workload.get("samples") or ()
        if isinstance(row, Mapping) and row.get("measured")
    ]
    if not samples or len(samples) != len(prompts):
        return None
    requests = []
    for sample, prompt in zip(samples, prompts, strict=True):
        seconds = sample.get("seconds")
        output = prompt.get("token_count") if isinstance(prompt, Mapping) else None
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, (int, float))
            or not math.isfinite(seconds)
            or seconds < 0
            or isinstance(output, bool)
            or not isinstance(output, int)
            or output < 0
        ):
            return None
        tokens = sample.get("prompt_tokens")
        requests.append(
            {
                "seconds": float(seconds),
                "prompt_tokens": tokens
                if isinstance(tokens, int) and not isinstance(tokens, bool)
                else None,
                "output_tokens": output,
            }
        )
    return {
        "requests": requests,
        "cold_start_included": workload.get("warmup_trials") == 0,
    }


def _passed(record: Mapping[str, Any]) -> int | None:
    measurements = (record.get("evidence") or {}).get("measurements") or {}
    checks = (measurements.get(_TRAJECTORY) or {}).get("task_checks")
    if isinstance(checks, Mapping) and checks.get("status") == "available":
        passed = checks.get("passed")
        return (
            passed if isinstance(passed, int) and not isinstance(passed, bool) else None
        )
    return None


def _priced(
    requests: Sequence[Mapping[str, Any]], price: Mapping[str, Any]
) -> tuple[float, int, float]:
    """Total cost, output tokens and request seconds for these requests."""

    output = sum(row["output_tokens"] for row in requests)
    seconds = math.fsum(row["seconds"] for row in requests)
    if price["unit"] == "gpu_hour":
        return price["price"] * price["gpus"] * seconds / 3600, output, seconds
    prompt = sum(row["prompt_tokens"] or 0 for row in requests)
    return (
        (prompt * price["input"] + output * price["output"]) / 1_000_000,
        output,
        seconds,
    )


def _per_million(total: float, output: int) -> float | None:
    return total / output * 1_000_000 if output else None


def role_cost(record: Mapping[str, Any], price: Mapping[str, Any]) -> dict[str, Any]:
    usage = _usage(record)
    if usage is None:
        return {
            "available": False,
            "reason": "no per-request token and timing evidence",
        }
    requests = usage["requests"]
    if (
        price["unit"] == "per_million_tokens"
        and price["input"]
        and any(row["prompt_tokens"] is None for row in requests)
    ):
        return {
            "available": False,
            "reason": "prompt token counts were not retained",
        }
    total, output, seconds = _priced(requests, price)
    passed = _passed(record)
    result = {
        "available": True,
        "basis": _GPU_BASIS if price["unit"] == "gpu_hour" else "per_token_list_price",
        "requests": len(requests),
        "request_seconds": seconds,
        "output_tokens": output,
        "total": total,
        "per_million_output_tokens": _per_million(total, output),
        "per_passed_check": total / passed if passed else None,
        "cold_start_included": usage["cold_start_included"],
        "steady_state_per_million_output_tokens": None,
    }
    if usage["cold_start_included"] and len(requests) > 1:
        # Without warmups the first request pays for model and cache warm-up;
        # exclude it so identical deployments compare as identical.
        steady, steady_output, _ = _priced(requests[1:], price)
        result["steady_state_per_million_output_tokens"] = _per_million(
            steady, steady_output
        )
    return result


def _steady(role: Mapping[str, Any]) -> float | None:
    """A role's cost per million output tokens without its cold start.

    A run with warmups is already steady state; a cold run excludes its first
    request (and has no steady figure when it made only one request).
    """

    if role["cold_start_included"]:
        value: float | None = role["steady_state_per_million_output_tokens"]
        return value
    value = role["per_million_output_tokens"]
    return value


def _comparison(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    if not (left["available"] and right["available"]):
        return {"unavailable": "cost is unavailable for at least one role"}
    if left["basis"] != right["basis"]:
        return {"unavailable": "reference and candidate are priced on different bases"}
    steady = left["cold_start_included"] or right["cold_start_included"]
    comparison: dict[str, Any] = {
        "per_million_output_tokens_basis": "steady_state" if steady else "all_requests"
    }
    lhs, rhs = _steady(left), _steady(right)
    if lhs and rhs is not None:
        comparison["per_million_output_tokens_ratio"] = rhs / lhs
    if (
        not steady
        and left["per_passed_check"]
        and right["per_passed_check"] is not None
    ):
        comparison["per_passed_check_ratio"] = (
            right["per_passed_check"] / left["per_passed_check"]
        )
    return comparison


def estimate(bundle: str | Path, pricing: Mapping[str, Any]) -> dict[str, Any]:
    from .pilot import _read_evidence

    prices = validate_pricing(pricing)
    directory = Path(bundle).resolve()
    manifest, hashes = _read_evidence(directory)
    roles = {}
    for role in ("reference", "candidate"):
        raw = json.loads((directory / f"{role}.run.json").read_text(encoding="utf-8"))
        roles[role] = role_cost(raw.get("record") or {}, prices[role])
    left, right = roles["reference"], roles["candidate"]
    comparison = _comparison(left, right)
    notes = []
    if any(r.get("basis") == _GPU_BASIS for r in roles.values()):
        notes.append(
            "GPU-hour costs use sequential single-request timing: an upper bound for a "
            "batching server, not its serving cost."
        )
    if any(r.get("cold_start_included") for r in roles.values()):
        notes.append(
            "No warmup trials: totals include the first request's cold start; the "
            "comparison uses steady-state cost (first request excluded)."
        )
    if prices["kind"] == "estimate":
        notes.append("Prices are estimates, not observed bills.")
    return {
        "schema": SCHEMA,
        "bundle_files_sha256": hashes,
        "verdict": manifest.get("verdict"),
        "pricing": prices,
        "reference": left,
        "candidate": right,
        "comparison": comparison,
        "notes": notes,
    }


def _money(value: Any, currency: str) -> str:
    return "unavailable" if value is None else f"{value:.6g} {currency}"


def render(report: Mapping[str, Any]) -> str:
    currency = report["pricing"]["currency"]
    lines = [
        f"# Cost ({report['pricing']['kind']}, {report['pricing']['source']}, "
        f"as of {report['pricing']['as_of']})",
        "",
    ]
    for role in ("reference", "candidate"):
        row = report[role]
        if not row["available"]:
            lines.append(f"- {role}: unavailable ({row['reason']})")
            continue
        lines.append(
            f"- {role}: {_money(row['total'], currency)} for {row['requests']} requests "
            f"and {row['output_tokens']} output tokens; "
            f"{_money(row['per_million_output_tokens'], currency)} per million output "
            f"tokens; {_money(row['per_passed_check'], currency)} per passed check "
            f"({row['basis']})"
        )
    for key, value in report["comparison"].items():
        shown = value if isinstance(value, str) else f"{value:.4g}"
        lines.append(f"- {key.replace('_', ' ')}: {shown}")
    lines += [""] + [f"_{note}_" for note in report["notes"]]
    return "\n".join(lines) + "\n"


def add_cost_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "cost", help="estimate cost from a bundle and an explicit pricing file"
    )
    parser.add_argument("bundle", type=Path)
    parser.add_argument(
        "--pricing", type=Path, required=True, help="metria.pricing.v1 JSON"
    )
    parser.add_argument(
        "--max-ratio",
        type=float,
        help="exit 1 unless candidate/reference cost per million output tokens is at most this",
    )
    parser.add_argument("--json", dest="json_output", action="store_true")


def cost_command(args: Any, stdout: TextIO) -> int:
    pricing = json.loads(args.pricing.read_text(encoding="utf-8"))
    report = estimate(args.bundle, pricing)
    if args.json_output:
        stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    else:
        stdout.write(render(report))
    if args.max_ratio is None:
        return 0
    if not math.isfinite(args.max_ratio) or args.max_ratio <= 0:
        raise CostError("--max-ratio must be a positive number")
    ratio = report["comparison"].get("per_million_output_tokens_ratio")
    # Fail closed: an unavailable ratio never satisfies a cost gate.
    return 0 if ratio is not None and ratio <= args.max_ratio else 1
