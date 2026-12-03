#!/usr/bin/env python3
"""Simulate coverage, type-I error and power of the paired task-check method.

Each scenario draws prompts with a shared per-prompt difficulty shift (so
seeds and checks within a prompt are correlated), evaluates
``metria.measurements.paired_quality`` and records how often the 95% interval
covers the true pass-rate change, excludes zero under A/A, and detects a real
drop. Deterministic: every scenario uses a fixed generator seed.

    uv run --locked python tools/qualification/paired_quality_simulation.py \
        --output artifacts/qualification/paired-quality/results.json
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from metria.measurements import paired_quality as pq

SCENARIOS = (
    # name, prompts, seeds, reference p, candidate p, correlation sd
    ("aa-40x3", 40, 3, 0.7, 0.7, 0.2),
    ("aa-100x1", 100, 1, 0.8, 0.8, 0.0),
    ("drop-0.10-40x3", 40, 3, 0.8, 0.7, 0.2),
    ("drop-0.25-40x3", 40, 3, 0.8, 0.55, 0.2),
    ("drop-0.10-100x3", 100, 3, 0.8, 0.7, 0.2),
)


def _clip(value: float) -> float:
    return min(max(value, 0.0), 1.0)


def _draw(
    generator: random.Random,
    prompts: int,
    seeds: int,
    ref: float,
    cand: float,
    sd: float,
):
    reference, candidate, true_delta = [], [], 0.0
    for prompt in range(prompts):
        shift = generator.gauss(0, sd)
        pr, pc = _clip(ref + shift), _clip(cand + shift)
        true_delta += (pc - pr) * seeds
        for seed in range(seeds):
            key = {
                "prompt_id": f"q{prompt}@seed{seed}",
                "check_id": "c",
                "definition_sha256": "d" * 64,
                "prompt_sha256": "p" * 64,
            }
            reference.append({**key, "passed": generator.random() < pr})
            candidate.append({**key, "passed": generator.random() < pc})
    return reference, candidate, true_delta / (prompts * seeds)


def run(simulations: int, resamples: int) -> dict:
    pq.BOOTSTRAP_RESAMPLES = resamples
    results = []
    for index, (name, prompts, seeds, ref, cand, sd) in enumerate(SCENARIOS):
        generator = random.Random(1000 + index)
        covered = excludes_zero = detects_drop = 0
        for _ in range(simulations):
            reference, candidate, truth = _draw(
                generator, prompts, seeds, ref, cand, sd
            )
            evidence, _ = pq.paired_comparison(reference, candidate)
            lower, upper = evidence["interval"]
            covered += lower <= truth <= upper
            excludes_zero += lower > 0 or upper < 0
            detects_drop += upper < 0
        results.append(
            {
                "scenario": name,
                "prompts": prompts,
                "seeds_per_prompt": seeds,
                "reference_pass_probability": ref,
                "candidate_pass_probability": cand,
                "prompt_difficulty_sd": sd,
                "coverage_of_realized_mean_delta": covered / simulations,
                "excludes_zero_rate": excludes_zero / simulations,
                "upper_bound_below_zero_rate": detects_drop / simulations,
            }
        )
    return {
        "schema": "metria.paired_quality_simulation.v1",
        "method": pq.METHOD,
        "method_version": pq.VERSION,
        "simulations_per_scenario": simulations,
        "bootstrap_resamples": resamples,
        "interpretation": "A/A rows estimate type-I error (excludes_zero_rate, nominal 0.05); "
        "drop rows estimate power (upper_bound_below_zero_rate). Coverage is of "
        "the realized mean change given the drawn prompt difficulties.",
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulations", type=int, default=400)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(run(args.simulations, args.resamples), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
