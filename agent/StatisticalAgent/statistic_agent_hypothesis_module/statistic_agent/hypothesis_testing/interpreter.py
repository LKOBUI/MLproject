"""LLM interface for interpreting general linear hypotheses."""

import json
import math
import os
from typing import Optional

from pydantic import ValidationError

from .exceptions import (
    HypothesisInterpretationError,
    HypothesisValidationError,
)
from .prompts import SYSTEM_PROMPT_LINEAR_HYPOTHESIS
from .schemas import HypothesisOutput


def _validate_inputs(
    user_request: str,
    parameter_names: list,
    provider: str,
    significance_level: float,
    temperature: float,
    coefficient_aliases: Optional[dict],
):
    if not isinstance(user_request, str) or not user_request.strip():
        raise ValueError("user_request cannot be empty.")

    if parameter_names is None:
        raise ValueError("parameter_names cannot be None.")

    parameter_names = list(parameter_names)
    if not parameter_names:
        raise ValueError("parameter_names cannot be empty.")

    if not all(isinstance(p, str) and p.strip() for p in parameter_names):
        raise ValueError("All parameter names must be non-empty strings.")

    if len(set(parameter_names)) != len(parameter_names):
        raise ValueError("Duplicate parameter names detected.")

    if not 0 < significance_level < 1:
        raise ValueError("significance_level must be between 0 and 1.")

    if not 0 <= temperature <= 2:
        raise ValueError("temperature must be between 0 and 2.")

    provider = provider.lower().strip()
    if provider not in {"ollama", "openai"}:
        raise ValueError("provider must be either 'ollama' or 'openai'.")

    aliases = coefficient_aliases or {}
    if not isinstance(aliases, dict):
        raise TypeError("coefficient_aliases must be a dictionary.")

    # Alias targets must be actual model parameters.
    for alias, canonical_name in aliases.items():
        if not isinstance(alias, str) or not alias.strip():
            raise ValueError("Alias names must be non-empty strings.")
        if canonical_name not in parameter_names:
            raise ValueError(
                f"Alias target {canonical_name!r} is not in parameter_names."
            )

    return parameter_names, provider, aliases


def _build_user_prompt(
    user_request: str,
    parameter_names: list,
    aliases: dict,
    significance_level: float,
) -> str:
    return f"""
Interpret the following general linear hypothesis.

REGRESSION PARAMETER NAMES (exact canonical names):
{json.dumps(parameter_names, indent=2)}

COEFFICIENT ALIASES (alias -> canonical parameter):
{json.dumps(aliases, indent=2)}

SIGNIFICANCE LEVEL (context only; do not perform a test):
{significance_level}

USER HYPOTHESIS:
{user_request}

Requirements:
1. Interpret every independent equality separately.
2. Normalize each equality with all parameter terms on the left.
3. Preserve nonzero numerical right-hand sides.
4. Resolve aliases to canonical parameter names.
5. Combine repeated terms and omit zero-weight terms.
6. Do not use any parameter absent from the supplied names.
7. Return JSON matching the system schema exactly.
"""


def _validate_result(result: HypothesisOutput, parameter_names: list) -> None:
    """Validate the parsed restrictions and normalize type metadata."""

    if result.status == "clarification_needed":
        if result.restrictions:
            raise HypothesisValidationError(
                "clarification_needed output must have no restrictions."
            )
        if not result.clarification.strip():
            raise HypothesisValidationError(
                "A clarification message is required."
            )
        return

    if not result.restrictions:
        raise HypothesisValidationError(
            "A ready hypothesis must contain at least one restriction."
        )

    allowed_parameters = set(parameter_names)

    for i, restriction in enumerate(result.restrictions, start=1):
        if not restriction.terms:
            raise HypothesisValidationError(
                f"Restriction {i} has no terms."
            )

        seen = set()
        for term in restriction.terms:
            if term.parameter not in allowed_parameters:
                raise HypothesisValidationError(
                    f"Restriction {i}: unknown parameter "
                    f"{term.parameter!r}."
                )
            if term.parameter in seen:
                raise HypothesisValidationError(
                    f"Restriction {i}: duplicate parameter "
                    f"{term.parameter!r}; combine its coefficients."
                )
            seen.add(term.parameter)

            if not math.isfinite(term.weight):
                raise HypothesisValidationError(
                    f"Restriction {i}: non-finite coefficient."
                )
            if math.isclose(term.weight, 0.0, abs_tol=1e-12):
                raise HypothesisValidationError(
                    f"Restriction {i}: zero-weight terms must be omitted."
                )

        if not math.isfinite(restriction.rhs):
            raise HypothesisValidationError(
                f"Restriction {i}: non-finite right-hand side."
            )

        # Derive this descriptive label in Python. Do not let an LLM's
        # classification cause an otherwise valid equation to fail.
        expected_type = (
            "coefficient_zero"
            if len(restriction.terms) == 1
            and math.isclose(restriction.rhs, 0.0, abs_tol=1e-12)
            else "general_linear"
        )
        restriction.restriction_type = expected_type


def interpret_hypothesis(
    user_request: str,
    parameter_names: list,
    provider: str = "ollama",
    model_name: str = "qwen2.5:3b",
    significance_level: float = 0.05,
    coefficient_aliases: Optional[dict] = None,
    openai_client=None,
    system_prompt: Optional[str] = None,
    temperature: float = 0.0,
) -> HypothesisOutput:
    """
    Interpret linear hypothesis equations with Ollama or OpenAI.

    Returns a validated HypothesisOutput Pydantic object.

    Note:
        significance_level is retained as request context for integration
        with the statistical agent. This function does not perform a test.
    """

    parameter_names, provider, aliases = _validate_inputs(
        user_request=user_request,
        parameter_names=parameter_names,
        provider=provider,
        significance_level=significance_level,
        temperature=temperature,
        coefficient_aliases=coefficient_aliases,
    )

    active_system_prompt = (
        system_prompt or SYSTEM_PROMPT_LINEAR_HYPOTHESIS
    )
    user_prompt = _build_user_prompt(
        user_request=user_request,
        parameter_names=parameter_names,
        aliases=aliases,
        significance_level=significance_level,
    )
    messages = [
        {"role": "system", "content": active_system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    raw_response = None

    try:
        if provider == "ollama":
            from ollama import chat

            response = chat(
                model=model_name,
                messages=messages,
                format=HypothesisOutput.model_json_schema(),
                options={"temperature": temperature},
            )
            raw_response = response["message"]["content"]

        else:
            # Import OpenAI only when that provider is selected. This keeps
            # Ollama-only installations lightweight.
            from openai import OpenAI, RateLimitError

            if openai_client is None:
                api_key = os.getenv("OPENAI_API_KEY")
                if not api_key:
                    raise ValueError(
                        "OPENAI_API_KEY is not configured."
                    )
                openai_client = OpenAI(api_key=api_key)

            try:
                response = openai_client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=temperature,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": "hypothesis_output",
                            "strict": True,
                            "schema": HypothesisOutput.model_json_schema(),
                        },
                    },
                )
            except RateLimitError as exc:
                if getattr(exc, "code", None) == "insufficient_quota":
                    message = (
                        "OpenAI API credits are exhausted. Check API billing "
                        "or switch to provider='ollama'."
                    )
                else:
                    message = f"OpenAI API rate limit reached: {exc}"
                raise HypothesisInterpretationError(message) from exc

            choice = response.choices[0]
            if choice.finish_reason == "length":
                raise HypothesisInterpretationError(
                    "LLM response was truncated."
                )
            if choice.message.refusal:
                raise HypothesisInterpretationError(
                    f"LLM refused the request: {choice.message.refusal}"
                )
            raw_response = choice.message.content

        if not raw_response:
            raise HypothesisInterpretationError(
                "LLM returned an empty response."
            )

        result = HypothesisOutput.model_validate_json(raw_response)
        _validate_result(result, parameter_names)
        return result

    except ValidationError as exc:
        raise HypothesisValidationError(
            "LLM response does not match HypothesisOutput schema: "
            f"{exc}\nRaw response: {raw_response}"
        ) from exc

    except (HypothesisValidationError, HypothesisInterpretationError):
        raise

    except Exception as exc:
        raise HypothesisInterpretationError(
            f"Hypothesis interpretation failed using "
            f"provider {provider!r}: {exc}"
        ) from exc
