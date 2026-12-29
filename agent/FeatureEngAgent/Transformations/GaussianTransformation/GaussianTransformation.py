"""
GaussianTransformation  (Distribution transformations)

Status: TODO (not implemented yet)
Python API / formula: QuantileTransformer(output_distribution='normal')

Source: "Feature transformation Rule.txt", section "Types of statistical transformations".
Registered in PipelineGenerator/rules/registry.json with status "TODO", so the pipeline never
calls it (G5) and lists it under planner.json transformation.skipped.
"""

STATUS = "TODO"


def GaussianTransformation(*args, **kwargs):
    # TODO: Distribution transformations. Write the implementation here, then set its status to READY in
    # registry.json and add a rule for it in rules.json and Rule.ipynb (step 8).
    raise NotImplementedError("GaussianTransformation: TODO (not implemented yet)")
