"""Paired, cluster-aware uncertainty for task-check outcome changes.

Reference and candidate check outcomes are joined by stable identity: prompt
ID, check ID, check definition digest, prompt digest and occurrence (trial)
order. Unmatched or duplicated observations make the comparison unavailable
instead of silently dropping data.

The independent unit is the *workload prompt*: repeated trials
(``<trial>:<id>``), sampled seed variants (``<id>@seed<n>``) and multiple
checks on one prompt are correlated, so they form one cluster. The paired effect is the change in pass
rate, ``sum(candidate - reference) / observations``, a ratio estimator over
clusters. Its 95% interval is a percentile bootstrap that resamples whole
clusters with a fixed seed, so results are reproducible. With few clusters the
bootstrap is unreliable; the method reports ``underpowered`` and withholds
bounds below ``MIN_CLUSTERS`` so a policy cannot pass on them.

Assumptions: clusters are exchangeable and independent; checks are
deterministic functions of the output. Identical seeds do not guarantee
identical random draws across engines, so a seeded pair is matched by
identity, not assumed to share sampling noise.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

METHOD = "metria.paired_task_check"
VERSION = "1"
CONFIDENCE = 0.95
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20260242
MIN_CLUSTERS = 10
_SEED_SUFFIX = re.compile(r"@seed-?\d+$")
_TRIAL_PREFIX = re.compile(r"^\d+:")
ASSUMPTION = (
    "workload prompts are independent, exchangeable clusters; seeds, trials and "
    "checks within a prompt are correlated and are resampled together"
)


def cluster_id(prompt_id: str) -> str:
    """Independent workload unit: the prompt ID without trial or seed markers.

    Measured trials are recorded as ``<trial>:<prompt>`` and sampled variants
    as ``<prompt>@seed<n>``; both repeat the same workload prompt.
    """

    return _SEED_SUFFIX.sub("", _TRIAL_PREFIX.sub("", prompt_id, count=1))


def _keyed(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, ...], bool]:
    keyed: dict[tuple[str, ...], bool] = {}
    occurrences: dict[tuple[str, ...], int] = defaultdict(int)
    for row in rows:
        base = (
            row["prompt_id"],
            row["check_id"],
            row["definition_sha256"],
            row["prompt_sha256"],
        )
        key = (*base, str(occurrences[base]))
        occurrences[base] += 1
        keyed[key] = bool(row["passed"])
    return keyed


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _bootstrap(clusters: Sequence[tuple[int, int]]) -> tuple[float, float]:
    generator = random.Random(BOOTSTRAP_SEED)
    count = len(clusters)
    estimates = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        total = difference = 0
        for _ in range(count):
            diff, size = clusters[generator.randrange(count)]
            difference += diff
            total += size
        estimates.append(difference / total)
    tail = (1 - CONFIDENCE) / 2
    return _percentile(estimates, tail), _percentile(estimates, 1 - tail)


def _categories(
    pairs: Mapping[tuple[str, ...], tuple[bool, bool]],
    categories: Mapping[str, str],
) -> list[dict[str, Any]]:
    grouped: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for key, (left, right) in pairs.items():
        name = categories.get(cluster_id(key[0]), "uncategorized")
        grouped[name].append((cluster_id(key[0]), int(right) - int(left)))
    rows = []
    for name, items in sorted(grouped.items()):
        rows.append(
            {
                "category": name,
                "observations": len(items),
                "clusters": len({cluster for cluster, _ in items}),
                "pass_rate_delta": sum(diff for _, diff in items) / len(items),
                "regressions": sum(diff < 0 for _, diff in items),
                "improvements": sum(diff > 0 for _, diff in items),
            }
        )
    return rows


def paired_comparison(
    reference: Sequence[Mapping[str, Any]],
    candidate: Sequence[Mapping[str, Any]],
    categories: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Evidence and metric values for paired reference/candidate check outcomes."""

    base = {
        "method": METHOD,
        "method_version": VERSION,
        "confidence": CONFIDENCE,
        "assumption": ASSUMPTION,
        "bootstrap": {
            "resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "unit": "workload prompt (trial prefix and seed suffix removed)",
            "interval": "percentile",
        },
        "minimum_clusters": MIN_CLUSTERS,
    }
    left, right = _keyed(reference), _keyed(candidate)
    if not left:
        return {**base, "status": "unavailable", "reason": "no check outcomes"}, {}
    unmatched = len(set(left) ^ set(right))
    if unmatched:
        return {
            **base,
            "status": "unavailable",
            "reason": "reference and candidate check observations do not pair",
            "unmatched_observations": unmatched,
        }, {}
    pairs = {key: (left[key], right[key]) for key in sorted(left)}
    clusters: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for key, (was, now) in pairs.items():
        cell = clusters[cluster_id(key[0])]
        cell[0] += int(now) - int(was)
        cell[1] += 1
    regressions = sum(was and not now for was, now in pairs.values())
    improvements = sum(now and not was for was, now in pairs.values())
    delta = (improvements - regressions) / len(pairs)
    evidence = {
        **base,
        "observations": len(pairs),
        "clusters": len(clusters),
        "missing_pairs": 0,
        "pass_rate_delta": delta,
        "discordant": {"regressions": regressions, "improvements": improvements},
        "categories": _categories(pairs, categories or {}),
        "multiplicity": "one interval per comparison; per-category rows are "
        "descriptive and carry no interval",
    }
    values: dict[str, float] = {
        "task_check_clusters": float(len(clusters)),
        "task_check_regressions": float(regressions),
    }
    from . import paired_exact

    if all(size == 1 for _, size in clusters.values()):
        # Independent pairs: the exact bound is valid at any sample size.
        exact, exact_values = paired_exact.exact_paired(
            regressions, improvements, len(pairs)
        )
        evidence["exact"] = exact
        values.update(exact_values)
    else:
        evidence["exact"] = paired_exact.not_applicable(
            "several correlated pairs per prompt; use the cluster bootstrap interval"
        )
    if len(clusters) < MIN_CLUSTERS:
        return {
            **evidence,
            "status": "underpowered",
            "reason": f"{len(clusters)} independent prompts; at least {MIN_CLUSTERS} "
            "are required for a paired interval",
        }, values
    lower, upper = _bootstrap([(diff, size) for diff, size in clusters.values()])
    evidence["interval"] = [lower, upper]
    values["task_pass_rate_paired_delta_lower"] = lower
    values["task_pass_rate_paired_delta_upper"] = upper
    return {**evidence, "status": "available"}, values
