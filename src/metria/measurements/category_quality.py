"""Category-level task-check quality and coverage (#247 step 2).

Policies can name a floor for the **worst** category rather than only the
overall pass rate, plus a minimum number of independent prompts per category
and full check coverage. Metrics are withheld, so criteria on them fail
closed as ``INSUFFICIENT_EVIDENCE``, when:

* no prompt declares a category;
* any prompt with checks has no category (an incomplete category set can
  never stand in for the whole workload).

Prompts without configured checks are never counted as successes: coverage
is reported separately as configured prompts over total prompts.

Per-category numbers are descriptive pass rates over check outcomes, with no
interval. Use the paired methods (#242) for inferential claims. This is not a
universal quality score.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

METHOD = "metria.category_quality"
VERSION = "1"


def summarize(
    reference: Sequence[Mapping[str, Any]],
    candidate: Sequence[Mapping[str, Any]],
    categories: Mapping[str, str],
    *,
    configured_prompts: int,
    total_prompts: int,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Evidence and metric values for per-category quality (reference, candidate)."""

    from .paired_quality import cluster_id

    base: dict[str, Any] = {"method": METHOD, "method_version": VERSION}
    values: dict[str, float] = {}
    if total_prompts > 0:
        values["task_check_coverage"] = configured_prompts / total_prompts
        base["check_coverage"] = values["task_check_coverage"]
    if not categories:
        return {
            **base,
            "status": "unavailable",
            "reason": "no prompt categories declared",
        }, values
    cells: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"reference": [0, 0], "candidate": [0, 0], "prompts": set()}
    )
    uncategorized: set[str] = set()
    for role, rows in (("reference", reference), ("candidate", candidate)):
        for row in rows:
            prompt = cluster_id(str(row["prompt_id"]))
            name = categories.get(prompt)
            if name is None:
                uncategorized.add(prompt)
                continue
            cell = cells[name]
            cell[role][0] += bool(row["passed"])
            cell[role][1] += 1
            cell["prompts"].add(prompt)
    if uncategorized:
        return {
            **base,
            "status": "incomplete",
            "reason": f"{len(uncategorized)} prompts with checks have no category",
        }, values
    rows_out = []
    for name, cell in sorted(cells.items()):
        ref_pass, ref_total = cell["reference"]
        cand_pass, cand_total = cell["candidate"]
        rows_out.append(
            {
                "category": name,
                "prompts": len(cell["prompts"]),
                "checks": cand_total,
                "reference_pass_rate": ref_pass / ref_total if ref_total else None,
                "candidate_pass_rate": cand_pass / cand_total if cand_total else None,
            }
        )
    complete = [
        r
        for r in rows_out
        if r["reference_pass_rate"] is not None and r["candidate_pass_rate"] is not None
    ]
    if len(complete) != len(rows_out):
        return {
            **base,
            "status": "incomplete",
            "reason": "a category lacks checks in one run",
            "categories": rows_out,
        }, values
    worst = min(complete, key=lambda r: (r["candidate_pass_rate"], r["category"]))
    deltas = [r["candidate_pass_rate"] - r["reference_pass_rate"] for r in complete]
    values.update(
        {
            "candidate_worst_category_pass_rate": worst["candidate_pass_rate"],
            "worst_category_pass_rate_delta": min(deltas),
            "min_category_prompts": float(min(r["prompts"] for r in complete)),
        }
    )
    return {
        **base,
        "status": "available",
        "categories": rows_out,
        "worst_category": worst["category"],
        "note": "descriptive per-category pass rates; no interval",
    }, values
