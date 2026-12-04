"""Stable identity of verification decision measurements."""

from ..models import MetricDefinition, MetricDirection
from .category_quality import METHOD as CATEGORY_METHOD
from .category_quality import VERSION as CATEGORY_VERSION
from .paired_exact import METHOD as EXACT_METHOD
from .paired_exact import VERSION as EXACT_VERSION
from .paired_quality import METHOD as PAIRED_METHOD
from .paired_quality import VERSION as PAIRED_VERSION

NAME = "metria.verification_impact"
VERSION = "1"
SCHEMA = "metria.verification_impact.v1"
DEFINITIONS = {
    "candidate_task_pass_rate": MetricDefinition(
        "candidate_task_pass_rate",
        "fraction",
        MetricDirection.HIGHER_IS_BETTER,
        "metria.task_check_comparison",
        "1",
    ),
    "reference_task_pass_rate": MetricDefinition(
        "reference_task_pass_rate",
        "fraction",
        MetricDirection.HIGHER_IS_BETTER,
        "metria.task_check_comparison",
        "1",
    ),
    "task_pass_rate_delta": MetricDefinition(
        "task_pass_rate_delta",
        "fraction_delta",
        MetricDirection.HIGHER_IS_BETTER,
        "metria.task_check_comparison",
        "1",
    ),
    "candidate_task_pass_rate_lower": MetricDefinition(
        "candidate_task_pass_rate_lower",
        "fraction",
        MetricDirection.HIGHER_IS_BETTER,
        "metria.task_pass_rate_interval",
        "1",
    ),
    "task_pass_rate_delta_lower": MetricDefinition(
        "task_pass_rate_delta_lower",
        "fraction_delta",
        MetricDirection.HIGHER_IS_BETTER,
        "metria.task_pass_rate_interval",
        "1",
    ),
    "task_pass_rate_delta_upper": MetricDefinition(
        "task_pass_rate_delta_upper",
        "fraction_delta",
        MetricDirection.HIGHER_IS_BETTER,
        "metria.task_pass_rate_interval",
        "1",
    ),
    "reference_repeatability": MetricDefinition(
        "reference_repeatability",
        "fraction",
        MetricDirection.HIGHER_IS_BETTER,
        "metria.observed_reference_repeatability",
        "1",
    ),
    "candidate_latency_seconds": MetricDefinition(
        "candidate_latency_seconds",
        "seconds",
        MetricDirection.LOWER_IS_BETTER,
        "metria.compatible_latency_impact",
        "1",
    ),
    "latency_ratio": MetricDefinition(
        "latency_ratio",
        "ratio",
        MetricDirection.LOWER_IS_BETTER,
        "metria.compatible_latency_impact",
        "1",
    ),
    "task_pass_rate_paired_delta_lower": MetricDefinition(
        "task_pass_rate_paired_delta_lower",
        "fraction_delta",
        MetricDirection.HIGHER_IS_BETTER,
        PAIRED_METHOD,
        PAIRED_VERSION,
    ),
    "task_pass_rate_paired_delta_upper": MetricDefinition(
        "task_pass_rate_paired_delta_upper",
        "fraction_delta",
        MetricDirection.HIGHER_IS_BETTER,
        PAIRED_METHOD,
        PAIRED_VERSION,
    ),
    "task_check_clusters": MetricDefinition(
        "task_check_clusters",
        "count",
        MetricDirection.HIGHER_IS_BETTER,
        PAIRED_METHOD,
        PAIRED_VERSION,
    ),
    "task_regression_rate_upper": MetricDefinition(
        "task_regression_rate_upper",
        "fraction",
        MetricDirection.LOWER_IS_BETTER,
        EXACT_METHOD,
        EXACT_VERSION,
    ),
    "task_check_coverage": MetricDefinition(
        "task_check_coverage",
        "fraction",
        MetricDirection.HIGHER_IS_BETTER,
        CATEGORY_METHOD,
        CATEGORY_VERSION,
    ),
    "candidate_worst_category_pass_rate": MetricDefinition(
        "candidate_worst_category_pass_rate",
        "fraction",
        MetricDirection.HIGHER_IS_BETTER,
        CATEGORY_METHOD,
        CATEGORY_VERSION,
    ),
    "worst_category_pass_rate_delta": MetricDefinition(
        "worst_category_pass_rate_delta",
        "fraction_delta",
        MetricDirection.HIGHER_IS_BETTER,
        CATEGORY_METHOD,
        CATEGORY_VERSION,
    ),
    "min_category_prompts": MetricDefinition(
        "min_category_prompts",
        "count",
        MetricDirection.HIGHER_IS_BETTER,
        CATEGORY_METHOD,
        CATEGORY_VERSION,
    ),
    "task_check_regressions": MetricDefinition(
        "task_check_regressions",
        "count",
        MetricDirection.LOWER_IS_BETTER,
        PAIRED_METHOD,
        PAIRED_VERSION,
    ),
}
