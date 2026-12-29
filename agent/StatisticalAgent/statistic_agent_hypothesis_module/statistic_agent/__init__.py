"""Top-level package for the statistical analysis agent."""

from .hypothesis_testing import (
    HypothesisOutput,
    HypothesisRestriction,
    HypothesisTerm,
    interpret_hypothesis,
    generate_restriction_matrix,
)

__all__ = [
    "HypothesisOutput",
    "HypothesisRestriction",
    "HypothesisTerm",
    "interpret_hypothesis",
    "generate_restriction_matrix",
]
