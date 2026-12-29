"""Linear hypothesis interpretation and restriction matrix utilities."""

from .exceptions import (
    HypothesisInterpretationError,
    HypothesisValidationError,
)
from .interpreter import interpret_hypothesis
from .matrix import generate_restriction_matrix
from .prompts import SYSTEM_PROMPT_LINEAR_HYPOTHESIS
from .schemas import (
    HypothesisOutput,
    HypothesisRestriction,
    HypothesisTerm,
)

__all__ = [
    "HypothesisInterpretationError",
    "HypothesisValidationError",
    "HypothesisOutput",
    "HypothesisRestriction",
    "HypothesisTerm",
    "SYSTEM_PROMPT_LINEAR_HYPOTHESIS",
    "interpret_hypothesis",
    "generate_restriction_matrix",
]
