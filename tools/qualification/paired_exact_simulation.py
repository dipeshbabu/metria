#!/usr/bin/env python3
"""Simulate the exact paired methods (#242 step 2).

For independent one-pair-per-prompt designs, this records:

* how often the one-sided 95% Clopper-Pearson bound covers the true
  regression probability (nominal: at least 0.95);
* the exact McNemar test's type-I error under A/A, where regressions and
  improvements are equally likely (nominal: at most 0.05);
* its power to detect a real drop.

Deterministic: each scenario uses a fixed generator seed.

    uv run --locked python tools/qualification/paired_exact_simulation.py \
        --output artifacts/qualification/paired-quality/exact.json
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from metria.measurements import paired_exact as pe

SCENARIOS = (
    # name, pairs, P(regression), P(improvement)
    ("aa-50", 50, 0.05, 0.05),
    ("aa-200", 200, 0.1, 0.1),
    ("drop-50", 50, 0.15, 0.02),
    ("drop-200", 200, 0.08, 0.02),
    ("rare-regressions-500", 500, 0.01, 0.0),
)


def run(simulations: int) -> dict:
    results = []
    for index, (name, pairs, p_regress, p_improve) in enumerate(SCENARIOS):
        generator = random.Random(4200 + index)
        covered = rejected = 0
        for _ in range(simulations):
            regressions = improvements = 0
            for _ in range(pairs):
                draw = generator.random()
                if draw < p_regress:
                    regressions += 1
                elif draw < p_regress + p_improve:
                    improvements += 1
            covered += pe.clopper_pearson_upper(regressions, pairs) >= p_regress
            rejected += pe.mcnemar_exact(regressions, improvements) < 0.05
        results.append(
            {
                "scenario": name,
                "pairs": pairs,
                "regression_probability": p_regress,
                "improvement_probability": p_improve,
                "upper_bound_coverage": covered / simulations,
                "mcnemar_rejection_rate": rejected / simulations,
            }
        )
    return {
        "schema": "metria.paired_exact_simulation.v1",
        "method": pe.METHOD,
        "method_version": pe.VERSION,
        "simulations_per_scenario": simulations,
        "interpretation": "upper_bound_coverage should be at least 0.95 in every "
        "scenario, up to Monte Carlo error (about +/-0.01 at 2000 simulations). "
        "mcnemar_rejection_rate is the type-I error in A/A rows (nominal at most "
        "0.05; the exact test is conservative) and the power in drop rows.",
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulations", type=int, default=2000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(run(args.simulations), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(text.encode("utf-8"))
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
