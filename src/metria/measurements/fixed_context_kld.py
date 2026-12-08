"""Fixed-context (teacher-forced) top-k KL divergence for endpoints (staged).

The staged trajectory KL estimate scores decode steps only while the two
runs' sampled tokens agree, so an early divergence leaves the rest of a
continuation unscored. A ``fixed_context`` block freezes the contexts instead:
each names a workload prompt and a token continuation (taken from a verified
reference run by ``metria recipe add-fixed-context``). After its sequential
trials, each run sends ``prompt + continuation`` token IDs to its server with
``prompt_logprobs`` and retains the top-k distribution at every continuation
position. Both runs therefore score identical conditioning contexts, including
positions after their own sampled outputs diverged.

KL uses ``approximate_topk_kl``: the union of visible tokens, a log floor for
one-sided tokens and one omitted-mass bucket, ``KL(reference || candidate)``
in nats. It is reported at every declared k because truncated estimates are
sensitive to k; they rank changes but are not calibrated distances. Servers
report their own log probabilities (vLLM's default is raw model logits); a
server configured for processed log probabilities cannot be detected here.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

from ..fidelity.measurement_math import approximate_topk_kl
from ..models import MetricDefinition, MetricDirection, MetricSummary, RunRecord
from ..protocols import InferenceRequest, MeasurementResult

FIXED_CONTEXT_KEY = "fixed_context"
NAME = "metria.fixed_context_kld"
VERSION = "0.1.0"
SCHEMA = "metria.fixed_context_capture.v1"
COMPARISON_SCHEMA = "metria.fixed_context_comparison.v1"
EVIDENCE_KEY = "fixed_context_kld"
QUALIFICATION = "staged"
MAX_TOP_K = 20
MAX_CONTEXTS = 256
MAX_CONTINUATION = 1024
MAX_POSITIONS = 8192
APPROXIMATION = (
    "server top-k prompt log probabilities on identical token contexts; union "
    "of visible tokens, log floor -30 for one-sided tokens, one omitted-mass "
    "bucket; KL(reference || candidate) in nats"
)
_TRAJECTORY = "kv_fidelity.decode_time_trajectory"
DEFINITIONS = MappingProxyType(
    {
        "mean_kl": MetricDefinition(
            "mean_kl", "nats", MetricDirection.LOWER_IS_BETTER, NAME, VERSION
        ),
        "max_kl": MetricDefinition(
            "max_kl", "nats", MetricDirection.LOWER_IS_BETTER, NAME, VERSION
        ),
        "top1_agreement": MetricDefinition(
            "top1_agreement",
            "fraction",
            MetricDirection.HIGHER_IS_BETTER,
            NAME,
            VERSION,
        ),
    }
)


def _integer(value: Any, label: str, low: int, high: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not low <= value <= high
    ):
        raise ValueError(
            f"fixed_context.{label} must be an integer from {low} to {high}"
        )
    return value


def _contexts(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        raise ValueError("fixed_context.contexts must be a non-empty list")
    if len(value) > MAX_CONTEXTS:
        raise ValueError(
            f"fixed_context.contexts allows at most {MAX_CONTEXTS} entries"
        )
    result, seen, positions = [], set(), 0
    for index, item in enumerate(value):
        label = f"fixed_context.contexts[{index}]"
        if not isinstance(item, Mapping) or set(item) != {"id", "continuation"}:
            raise ValueError(f"{label} must have exactly id and continuation")
        prompt_id = item["id"]
        if not isinstance(prompt_id, str) or not prompt_id or prompt_id in seen:
            raise ValueError(f"{label}.id must be a unique non-empty string")
        seen.add(prompt_id)
        tokens = item["continuation"]
        if (
            not isinstance(tokens, Sequence)
            or isinstance(tokens, (str, bytes))
            or not 1 <= len(tokens) <= MAX_CONTINUATION
            or any(
                isinstance(t, bool) or not isinstance(t, int) or t < 0 for t in tokens
            )
        ):
            raise ValueError(
                f"{label}.continuation must be 1 to {MAX_CONTINUATION} token IDs"
            )
        positions += len(tokens)
        result.append({"id": prompt_id, "continuation": [int(t) for t in tokens]})
    if positions > MAX_POSITIONS:
        raise ValueError(f"fixed_context scores at most {MAX_POSITIONS} positions")
    return result


def fixed_context_settings(config: Mapping[str, Any]) -> dict[str, Any] | None:
    """Validate the optional ``fixed_context`` block of an endpoint workload."""

    value = config.get(FIXED_CONTEXT_KEY)
    if value is None:
        return None
    allowed = {"top_k", "k_values", "source", "contexts"}
    if not isinstance(value, Mapping) or set(value) - allowed:
        raise ValueError(
            "fixed_context accepts only top_k, k_values, source and contexts"
        )
    top_k = _integer(value.get("top_k", MAX_TOP_K), "top_k", 1, MAX_TOP_K)
    raw_ks = value.get("k_values", [top_k])
    if (
        not isinstance(raw_ks, Sequence)
        or isinstance(raw_ks, (str, bytes))
        or not raw_ks
    ):
        raise ValueError("fixed_context.k_values must be a non-empty list")
    ks = sorted({_integer(k, "k_values", 1, top_k) for k in raw_ks})
    if ks[-1] != top_k:
        raise ValueError("fixed_context.k_values must include top_k")
    source = value.get("source", {})
    if not isinstance(source, Mapping) or any(
        not isinstance(k, str) or not isinstance(v, str) for k, v in source.items()
    ):
        raise ValueError("fixed_context.source must map strings to strings")
    return {
        "top_k": top_k,
        "k_values": ks,
        "source": dict(source),
        "contexts": _contexts(value.get("contexts")),
    }


def _digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def contexts_digest(settings: Mapping[str, Any]) -> str:
    return _digest({"top_k": settings["top_k"], "contexts": settings["contexts"]})


def measure(
    session: Any, rows: Sequence[Mapping[str, Any]], settings: Mapping[str, Any]
) -> dict[str, Any]:
    """Score every frozen context on this run's server; return bounded evidence."""

    score = getattr(session, "score_context", None)
    if score is None:
        raise RuntimeError("this runtime session cannot score fixed contexts")
    by_id = {row["id"]: row for row in rows}
    retained = []
    for context in settings["contexts"]:
        row = by_id.get(context["id"])
        if row is None:
            raise ValueError(
                f"fixed context {context['id']!r} names no workload prompt"
            )
        request = InferenceRequest(prompt=row["prompt"], generation=row["generation"])
        prompt_ids, distributions = score(
            request, context["continuation"], settings["top_k"]
        )
        retained.append(
            {
                "id": context["id"],
                "prompt_sha256": hashlib.sha256(row["prompt"].encode()).hexdigest(),
                "context_sha256": _digest([*prompt_ids, *context["continuation"]]),
                "prompt_tokens": len(prompt_ids),
                "positions": [
                    sorted(
                        ([int(t), float(lp)] for t, lp in dist.items()),
                        key=lambda pair: (-pair[1], pair[0]),
                    )
                    for dist in distributions
                ],
            }
        )
    return {
        "schema": SCHEMA,
        "method": NAME,
        "method_version": VERSION,
        "qualification": QUALIFICATION,
        "distributions": "server-reported prompt log probabilities",
        "top_k": settings["top_k"],
        "contexts_sha256": contexts_digest(settings),
        "contexts": retained,
    }


def gaps(
    evidence: Any, settings: Mapping[str, Any], observed: Sequence[Any]
) -> list[str]:
    """Evidence gaps for a run that declared a fixed-context pass."""

    message = ["declared fixed-context evidence is missing or incomplete"]
    if (
        not isinstance(evidence, Mapping)
        or evidence.get("schema") != SCHEMA
        or evidence.get("method_version") != VERSION
        or evidence.get("contexts_sha256") != contexts_digest(settings)
    ):
        return message
    contexts = evidence.get("contexts")
    if not isinstance(contexts, Sequence) or len(contexts) != len(settings["contexts"]):
        return message
    for row, declared in zip(contexts, settings["contexts"], strict=True):
        positions = row.get("positions") if isinstance(row, Mapping) else None
        if (
            row.get("id") != declared["id"]
            or not isinstance(positions, Sequence)
            or len(positions) != len(declared["continuation"])
            or not all(isinstance(p, Sequence) and p for p in positions)
        ):
            return message
    if len(observed) != len(settings["contexts"]):
        return message
    return []


def _evidence(record: RunRecord) -> Mapping[str, Any]:
    measurements = record.evidence.get("measurements")
    capture = (
        measurements.get(_TRAJECTORY) if isinstance(measurements, Mapping) else None
    )
    value = capture.get(EVIDENCE_KEY) if isinstance(capture, Mapping) else None
    if not isinstance(value, Mapping) or value.get("schema") != SCHEMA:
        raise ValueError(f"run {record.run_id!r} has no fixed-context evidence")
    if value.get("method_version") != VERSION:
        raise ValueError(f"run {record.run_id!r} used another fixed-context method")
    return value


def _distribution(pairs: Any, label: str) -> dict[int, float]:
    if not isinstance(pairs, Sequence) or not pairs:
        raise ValueError(f"{label} has no distribution")
    result: dict[int, float] = {}
    for pair in pairs:
        if not isinstance(pair, Sequence) or len(pair) != 2:
            raise ValueError(f"{label} has a malformed entry")
        token, logprob = pair
        if (
            isinstance(token, bool)
            or not isinstance(token, int)
            or isinstance(logprob, bool)
            or not isinstance(logprob, (int, float))
            or not math.isfinite(logprob)
            or logprob > 0
        ):
            raise ValueError(f"{label} has an invalid token or log probability")
        result[token] = float(logprob)
    return result


def _top(dist: Mapping[int, float], k: int) -> dict[int, float]:
    return dict(sorted(dist.items(), key=lambda item: (-item[1], item[0]))[:k])


def _pairs(
    reference: Mapping[str, Any], candidate: Mapping[str, Any]
) -> list[tuple[str, int, dict[int, float], dict[int, float]]]:
    """Aligned (context, step, reference, candidate) distributions."""

    if reference.get("top_k") != candidate.get("top_k"):
        raise ValueError("reference and candidate used different top-k widths")
    if reference.get("contexts_sha256") != candidate.get("contexts_sha256"):
        raise ValueError("reference and candidate scored different fixed contexts")
    left, right = reference.get("contexts"), candidate.get("contexts")
    if (
        not isinstance(left, Sequence)
        or not isinstance(right, Sequence)
        or len(left) != len(right)
    ):
        raise ValueError("fixed-context evidence covers different contexts")
    aligned = []
    for ref_row, cand_row in zip(left, right, strict=True):
        if ref_row.get("id") != cand_row.get("id") or ref_row.get(
            "context_sha256"
        ) != cand_row.get("context_sha256"):
            raise ValueError(
                f"fixed context {ref_row.get('id')!r} was conditioned on different tokens"
            )
        ref_positions, cand_positions = ref_row["positions"], cand_row["positions"]
        if len(ref_positions) != len(cand_positions) or not ref_positions:
            raise ValueError(f"fixed context {ref_row['id']!r} positions differ")
        for step, (ref_pairs, cand_pairs) in enumerate(
            zip(ref_positions, cand_positions, strict=True)
        ):
            label = f"fixed context {ref_row['id']!r} step {step}"
            aligned.append(
                (
                    ref_row["id"],
                    step,
                    _distribution(ref_pairs, "reference " + label),
                    _distribution(cand_pairs, "candidate " + label),
                )
            )
    return aligned


def compare(
    reference: Mapping[str, Any], candidate: Mapping[str, Any], k_values: Sequence[int]
) -> dict[str, Any]:
    aligned = _pairs(reference, candidate)
    top_k = int(reference["top_k"])
    by_k: dict[str, dict[str, float]] = {}
    per_context: dict[str, list[float]] = {}
    for k in k_values:
        values = [approximate_topk_kl(_top(p, k), _top(q, k)) for _, _, p, q in aligned]
        by_k[str(k)] = {"mean_kl": statistics.fmean(values), "max_kl": max(values)}
        if k == top_k:
            for (context, _, _, _), value in zip(aligned, values, strict=True):
                per_context.setdefault(context, []).append(value)
    agreement = sum(_top(p, 1).keys() == _top(q, 1).keys() for _, _, p, q in aligned)
    return {
        "scored_positions": len(aligned),
        "coverage": 1.0,
        "by_k": by_k,
        "top1_agreement": agreement / len(aligned),
        "per_context": [
            {
                "id": context,
                "positions": len(values),
                "mean_kl": statistics.fmean(values),
            }
            for context, values in per_context.items()
        ],
    }


class FixedContextDivergenceAnalysis:
    """Top-k KL between two runs scored on identical frozen contexts (staged)."""

    name = NAME
    version = VERSION

    def __init__(self, settings: Mapping[str, Any]) -> None:
        self.settings = dict(settings)

    def analyze(self, left: RunRecord, right: RunRecord) -> MeasurementResult:
        reference, candidate = _evidence(left), _evidence(right)
        digest = contexts_digest(self.settings)
        if reference.get("contexts_sha256") != digest:
            raise ValueError(
                "fixed-context evidence does not match the declared contexts"
            )
        result = compare(reference, candidate, self.settings["k_values"])
        top = result["by_k"][str(self.settings["top_k"])]
        values = {
            "mean_kl": top["mean_kl"],
            "max_kl": top["max_kl"],
            "top1_agreement": result["top1_agreement"],
        }
        metrics = {
            name: MetricSummary(
                definition=DEFINITIONS[name],
                value=value,
                aggregation="derived",
                coverage=result["coverage"],
            )
            for name, value in values.items()
        }
        return MeasurementResult(
            metrics=metrics,
            evidence={
                "schema": COMPARISON_SCHEMA,
                "method": NAME,
                "method_version": VERSION,
                "qualification": QUALIFICATION,
                "approximation": APPROXIMATION,
                "top_k": self.settings["top_k"],
                "k_values": list(self.settings["k_values"]),
                "contexts_sha256": digest,
                "source": dict(self.settings["source"]),
                **result,
            },
        )
