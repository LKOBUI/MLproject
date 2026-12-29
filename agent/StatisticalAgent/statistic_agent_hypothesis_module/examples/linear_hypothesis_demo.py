"""Runnable example for the statistical agent's linear hypothesis module."""

from statistic_agent.hypothesis_testing import (
    SYSTEM_PROMPT_LINEAR_HYPOTHESIS,
    interpret_hypothesis,
    generate_restriction_matrix,
)


def main():
    parameter_names = ["Intercept", "Brain", "Height", "Weight"]

    user_request = """
    Need to check null hypothesis:
    (i) Brain = 0
    (ii) Brain + 2*Height = Weight
    """

    result = interpret_hypothesis(
        user_request=user_request,
        parameter_names=parameter_names,
        provider="ollama",          # Change to "openai" if required
        model_name="qwen2.5:3b",    # Or "llama3.2:latest"
        significance_level=0.05,
        coefficient_aliases=None,
        system_prompt=SYSTEM_PROMPT_LINEAR_HYPOTHESIS,
        temperature=0.0,
    )

    print("Interpretation:")
    print(result.model_dump_json(indent=2))

    R, q = generate_restriction_matrix(result, parameter_names)

    print("\nRestriction matrix R:")
    print(R)
    print("\nRestriction vector q:")
    print(q)


if __name__ == "__main__":
    main()
