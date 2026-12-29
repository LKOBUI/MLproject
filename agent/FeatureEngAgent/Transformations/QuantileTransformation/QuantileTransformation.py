"""
QuantileTransformation  (Distribution transformations)

Status: TODO (not implemented yet)
Python API / formula: QuantileTransformer

As a target variable transformation ("Quantile: Map distribution to normal or uniform") it is
not planned.

Source: "Feature transformation Rule.txt", section "Types of statistical transformations".
Registered in PipelineGenerator/rules/registry.json with status "TODO", so the pipeline never
calls it (G5) and lists it under planner.json transformation.skipped.
"""

STATUS = "TODO"


def QuantileTransformation(*args, **kwargs):
    # TODO: Distribution transformations. Write the implementation here, then set its status to READY in
    # registry.json and add a rule for it in rules.json and Rule.ipynb (step 8).
    raise NotImplementedError("QuantileTransformation: TODO (not implemented yet)")
