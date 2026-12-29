"""Construct restriction matrices for H0: R @ beta = q."""

import numpy as np

from .exceptions import HypothesisValidationError


def generate_restriction_matrix(hypothesis, parameter_names):
    """
    Build R and q from a validated HypothesisOutput.

    Args:
        hypothesis: HypothesisOutput returned by interpret_hypothesis().
        parameter_names: Exact regression coefficient order used to fit
            the regression model.

    Returns:
        R: float ndarray with shape (number_of_restrictions, number_params).
        q: float ndarray with shape (number_of_restrictions,).

    The order of parameter_names must match the fitted model's
    coefficient order exactly.
    """

    if hypothesis.status != "ready":
        raise HypothesisValidationError(
            "Hypothesis is not ready for matrix generation: "
            f"{hypothesis.clarification}"
        )

    parameter_names = list(parameter_names)
    if not parameter_names:
        raise ValueError("parameter_names cannot be empty.")
    if len(set(parameter_names)) != len(parameter_names):
        raise ValueError("Duplicate parameter names detected.")

    parameter_index = {
        name: index for index, name in enumerate(parameter_names)
    }

    rows = []
    rhs_values = []

    for i, restriction in enumerate(hypothesis.restrictions, start=1):
        row = np.zeros(len(parameter_names), dtype=float)

        if not restriction.terms:
            raise HypothesisValidationError(
                f"Restriction {i} has no terms."
            )

        for term in restriction.terms:
            if term.parameter not in parameter_index:
                raise HypothesisValidationError(
                    f"Unknown parameter in restriction {i}: "
                    f"{term.parameter!r}"
                )

            weight = float(term.weight)
            if not np.isfinite(weight):
                raise HypothesisValidationError(
                    f"Non-finite coefficient in restriction {i}."
                )

            row[parameter_index[term.parameter]] += weight

        rhs = float(restriction.rhs)
        if not np.isfinite(rhs):
            raise HypothesisValidationError(
                f"Non-finite RHS in restriction {i}."
            )
        if np.allclose(row, 0.0):
            raise HypothesisValidationError(
                f"Restriction {i} has an all-zero coefficient row."
            )

        rows.append(row)
        rhs_values.append(rhs)

    R = np.asarray(rows, dtype=float)
    q = np.asarray(rhs_values, dtype=float)

    if R.shape != (len(hypothesis.restrictions), len(parameter_names)):
        raise HypothesisValidationError(
            "Unexpected restriction matrix dimensions."
        )
    if q.shape != (R.shape[0],):
        raise HypothesisValidationError(
            "Restriction vector dimensions do not match R."
        )

    return R, q
