"""Pydantic schemas for LLM-interpreted linear hypotheses."""

from typing import List, Literal
from pydantic import BaseModel, ConfigDict


class HypothesisTerm(BaseModel):
    """A regression parameter and its coefficient in one restriction."""

    model_config = ConfigDict(extra="forbid")

    parameter: str
    weight: float


class HypothesisRestriction(BaseModel):
    """One normalized linear restriction: sum(weight * parameter) = rhs."""

    model_config = ConfigDict(extra="forbid")

    id: str
    original_equation: str
    normalized_equation: str
    restriction_type: Literal["coefficient_zero", "general_linear"]
    terms: List[HypothesisTerm]
    rhs: float


class HypothesisOutput(BaseModel):
    """Structured interpretation returned by the LLM."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ready", "clarification_needed"]
    restrictions: List[HypothesisRestriction]
    clarification: str
