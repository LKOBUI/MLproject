"""Domain-specific exceptions for hypothesis interpretation."""


class HypothesisInterpretationError(RuntimeError):
    """Raised when an LLM provider or interpretation step fails."""


class HypothesisValidationError(ValueError):
    """Raised when the interpreted restrictions fail validation."""
