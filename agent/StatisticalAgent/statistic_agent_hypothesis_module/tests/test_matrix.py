import numpy as np

from statistic_agent.hypothesis_testing import (
    HypothesisOutput,
    generate_restriction_matrix,
)


def test_build_restriction_matrix():
    hypothesis = HypothesisOutput.model_validate({
        "status": "ready",
        "clarification": "",
        "restrictions": [
            {
                "id": "H1",
                "original_equation": "Brain = 0",
                "normalized_equation": "Brain = 0",
                "restriction_type": "coefficient_zero",
                "terms": [{"parameter": "Brain", "weight": 1}],
                "rhs": 0,
            },
            {
                "id": "H2",
                "original_equation": "Brain + 2*Height = Weight",
                "normalized_equation": "Brain + 2*Height - Weight = 0",
                "restriction_type": "general_linear",
                "terms": [
                    {"parameter": "Brain", "weight": 1},
                    {"parameter": "Height", "weight": 2},
                    {"parameter": "Weight", "weight": -1},
                ],
                "rhs": 0,
            },
        ],
    })

    names = ["Intercept", "Brain", "Height", "Weight"]
    R, q = generate_restriction_matrix(hypothesis, names)

    expected_R = np.array([
        [0, 1, 0, 0],
        [0, 1, 2, -1],
    ], dtype=float)
    expected_q = np.array([0, 0], dtype=float)

    np.testing.assert_allclose(R, expected_R)
    np.testing.assert_allclose(q, expected_q)
