# Statistical Agent — Linear Hypothesis Testing Module

This package separates the linear-hypothesis workflow into small modules
that can be imported into a larger statistical analysis agent.

## Directory structure

```text
statistic_agent_hypothesis_module/
├── statistic_agent/
│   ├── __init__.py
│   └── hypothesis_testing/
│       ├── __init__.py
│       ├── exceptions.py
│       ├── interpreter.py
│       ├── matrix.py
│       ├── prompts.py
│       └── schemas.py
├── examples/
│   └── linear_hypothesis_demo.py
├── tests/
│   └── test_matrix.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Installation

Activate your existing Conda environment, then from this directory run:

```bash
pip install -r requirements.txt
pip install -e .
```

Ollama must be running and the selected model must already be available:

```bash
ollama pull qwen2.5:3b
ollama list
```

For OpenAI, configure `OPENAI_API_KEY` in your shell or `.env` file.
ChatGPT subscriptions and API billing are separate.

## Quick start: Ollama on NVIDIA GB10

Ollama handles model inference and GPU placement. This Python package does
not need custom CUDA code.

```python
from statistic_agent.hypothesis_testing import (
    SYSTEM_PROMPT_LINEAR_HYPOTHESIS,
    interpret_hypothesis,
    generate_restriction_matrix,
)

parameter_names = ["Intercept", "Brain", "Height", "Weight"]

user_request = """
Need to check null hypothesis:
(i) Brain = 0
(ii) Brain + 2*Height = Weight
"""

result = interpret_hypothesis(
    user_request=user_request,
    parameter_names=parameter_names,
    provider="ollama",
    model_name="qwen2.5:3b",
    significance_level=0.05,
    system_prompt=SYSTEM_PROMPT_LINEAR_HYPOTHESIS,
    temperature=0.0,
)

R, q = generate_restriction_matrix(result, parameter_names)

print(result.model_dump_json(indent=2))
print("R =", R)
print("q =", q)
```

Expected matrix:

```text
R =
[[ 0.  1.  0.  0.]
 [ 0.  1.  2. -1.]]

q = [0. 0.]
```

## OpenAI provider

```python
import os
from openai import OpenAI
from statistic_agent.hypothesis_testing import (
    SYSTEM_PROMPT_LINEAR_HYPOTHESIS,
    interpret_hypothesis,
)

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

result = interpret_hypothesis(
    user_request=user_request,
    parameter_names=parameter_names,
    provider="openai",
    model_name="gpt-4o",
    openai_client=client,
    system_prompt=SYSTEM_PROMPT_LINEAR_HYPOTHESIS,
    temperature=0.0,
)
```

An OpenAI API project with available API billing is required.

## Integration into the larger statistical agent

Keep the package as a domain module. Your regression agent can call it
without importing notebook cells or unrelated retrieval/data-processing
dependencies:

```python
from statistic_agent.hypothesis_testing import (
    interpret_hypothesis,
    generate_restriction_matrix,
)

hypothesis = interpret_hypothesis(...)
R, q = generate_restriction_matrix(hypothesis, parameter_names)
```

The `parameter_names` order must exactly match the fitted regression
coefficient order (for example, `model.params.index`).

## Responsibilities

| Module | Responsibility |
|---|---|
| `prompts.py` | LLM system prompt |
| `schemas.py` | Pydantic response models |
| `interpreter.py` | Ollama/OpenAI calls and response validation |
| `matrix.py` | Build NumPy restriction matrix `R` and vector `q` |
| `exceptions.py` | Domain-specific errors |
| `__init__.py` | Public package interface |

## Important statistical boundary

`interpret_hypothesis()` interprets restrictions; it does not run a
statistical test. `significance_level` is retained as context for the
larger workflow. The downstream testing layer should use the fitted
model, `R`, `q`, and alpha to run the appropriate F/Wald test.

This module performs structural validation, not a complete independent
symbolic proof that the LLM's normalized equation matches the user's
original equation. For high-assurance use, add a SymPy-based symbolic
verification layer before statistical testing.

## Tests

```bash
pip install pytest
pytest -q
```
