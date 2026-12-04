"""Exact paired methods and fixed-budget trial design (#242 step 2).

When each workload prompt contributes exactly **one** reference/candidate
pair, the pairs are independent. Two exact (non-asymptotic) quantities are
then available:

* the **exact McNemar test**: a two-sided binomial test of whether
  regressions and improvements are equally likely among discordant pairs;
* an **exact one-sided Clopper-Pearson upper bound** on the regression rate,
  the fraction of pairs that pass on the reference and fail on the
  candidate. A policy can require, for example, "at most 5% of prompts
  regress, at 95% confidence". The bound is conservative at any sample size,
  so small samples cannot pass a tight limit.

With several observations per prompt (seeds, trials, checks), pairs are
correlated. The exact methods do not apply, and the cluster bootstrap in
``paired_quality`` is used instead.

``required_prompts`` is a fixed-budget design for a paired non-inferiority
margin. It uses a normal approximation for the paired difference, assuming
no true change and a per-prompt discordance probability that you supply. It
is a planning aid, not a guarantee. No sequential stopping rule is offered.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any, TextIO

METHOD = "metria.exact_paired_regression"
VERSION = "1"
CONFIDENCE = 0.95


def _binomial_cdf(successes: int, trials: int, probability: float) -> float:
    """P(X <= successes) for X ~ Binomial(trials, probability), in log space."""

    if probability <= 0:
        return 1.0
    if probability >= 1:
        return 1.0 if successes >= trials else 0.0
    log_p, log_q = math.log(probability), math.log1p(-probability)
    terms = [
        math.lgamma(trials + 1)
        - math.lgamma(k + 1)
        - math.lgamma(trials - k + 1)
        + k * log_p
        + (trials - k) * log_q
        for k in range(successes + 1)
    ]
    peak = max(terms)
    return min(1.0, math.exp(peak) * sum(math.exp(t - peak) for t in terms))


def clopper_pearson_upper(
    successes: int, trials: int, confidence: float = CONFIDENCE
) -> float:
    """Exact one-sided upper confidence bound for a binomial proportion."""

    if trials < 1 or not 0 <= successes <= trials:
        raise ValueError("need 0 <= successes <= trials and at least one trial")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if successes == trials:
        return 1.0
    alpha = 1 - confidence
    low, high = successes / trials, 1.0
    for _ in range(80):  # bisection: P(X <= successes; p) decreases in p
        middle = (low + high) / 2
        if _binomial_cdf(successes, trials, middle) > alpha:
            low = middle
        else:
            high = middle
    return high


def mcnemar_exact(regressions: int, improvements: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts."""

    if regressions < 0 or improvements < 0:
        raise ValueError("discordant counts must be non-negative")
    discordant = regressions + improvements
    if discordant == 0:
        return 1.0
    tail = _binomial_cdf(min(regressions, improvements), discordant, 0.5)
    return min(1.0, 2 * tail)


def exact_paired(
    regressions: int, improvements: int, pairs: int
) -> tuple[dict[str, Any], dict[str, float]]:
    """Evidence and metric values for independent one-pair-per-prompt designs."""

    if pairs < 1 or regressions + improvements > pairs:
        raise ValueError("discordant pairs cannot exceed the number of pairs")
    upper = clopper_pearson_upper(regressions, pairs)
    evidence = {
        "method": METHOD,
        "method_version": VERSION,
        "status": "available",
        "design": "one independent pair per workload prompt",
        "pairs": pairs,
        "mcnemar_p_two_sided": mcnemar_exact(regressions, improvements),
        "regression_rate": regressions / pairs,
        "regression_rate_upper": upper,
        "confidence": CONFIDENCE,
        "bound": "exact one-sided Clopper-Pearson",
    }
    return evidence, {"task_regression_rate_upper": upper}


def not_applicable(reason: str) -> dict[str, Any]:
    return {
        "method": METHOD,
        "method_version": VERSION,
        "status": "not_applicable",
        "reason": reason,
    }


def required_prompts(
    margin: float, discordance: float, alpha: float = 0.05, power: float = 0.8
) -> dict[str, Any]:
    """Independent prompts needed for a one-sided paired non-inferiority test."""

    if not 0 < margin < 1 or not 0 < discordance <= 1:
        raise ValueError("margin must be in (0, 1) and discordance in (0, 1]")
    if not 0 < alpha < 0.5 or not 0.5 < power < 1:
        raise ValueError("alpha must be in (0, 0.5) and power in (0.5, 1)")
    normal = NormalDist()
    z = normal.inv_cdf(1 - alpha) + normal.inv_cdf(power)
    prompts = math.ceil((z * math.sqrt(discordance) / margin) ** 2)
    return {
        "method": "metria.paired_trial_design",
        "version": "1",
        "margin": margin,
        "discordance": discordance,
        "alpha_one_sided": alpha,
        "power": power,
        "independent_prompts": prompts,
        "assumptions": "normal approximation for the paired difference; no true "
        "change; per-prompt discordance probability as given; one independent pair "
        "per prompt. Seeds or repeated checks per prompt do not add independent units.",
    }


def add_trial_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "trial-design", help="prompts needed for a paired non-inferiority margin"
    )
    parser.add_argument(
        "--margin", type=float, required=True, help="for example 0.02 for 2 points"
    )
    parser.add_argument(
        "--discordance",
        type=float,
        required=True,
        help="expected fraction of prompts whose outcome changes",
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--power", type=float, default=0.8)
    parser.add_argument("--json", dest="json_output", action="store_true")


def trial_command(args: Any, stdout: TextIO) -> int:
    import json

    design = required_prompts(args.margin, args.discordance, args.alpha, args.power)
    if args.json_output:
        stdout.write(json.dumps(design, indent=2, sort_keys=True) + "\n")
    else:
        stdout.write(
            f"{design['independent_prompts']} independent prompts for a margin of "
            f"{args.margin:g} at one-sided alpha {args.alpha:g} and power "
            f"{args.power:g} (discordance {args.discordance:g}; normal approximation)\n"
        )
    return 0
