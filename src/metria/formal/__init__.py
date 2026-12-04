"""Formal verification contracts, kept separate from empirical verification.

Nothing here claims that a model or engine is correct. A formal result covers
one explicitly specified property, under stated assumptions, over a stated
domain and scope; empirical verdicts (VERIFIED, PASS, ...) keep their meaning.
"""

from .contracts import (
    OBLIGATION_SCHEMA,
    REQUIREMENT_SCHEMA,
    RESULT_SCHEMA,
    FormalContractError,
    canonical_json,
    load_document,
    obligation_digest,
    project,
    satisfies,
    validate_obligation,
    validate_requirement,
    validate_result,
)

__all__ = [
    "OBLIGATION_SCHEMA",
    "REQUIREMENT_SCHEMA",
    "RESULT_SCHEMA",
    "FormalContractError",
    "canonical_json",
    "load_document",
    "obligation_digest",
    "project",
    "satisfies",
    "validate_obligation",
    "validate_requirement",
    "validate_result",
]
