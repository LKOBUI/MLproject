"""
EmpiricalCDFTransformation  (Distribution transformations)

Status: TODO (not implemented yet)
Python API / formula: scipy.stats.ecdf()

Source: "Feature transformation Rule.txt", section "Types of statistical transformations".
Registered in PipelineGenerator/rules/registry.json with status "TODO", so the pipeline never
calls it (G5) and lists it under planner.json transformation.skipped.
"""

STATUS = "TODO"


def EmpiricalCDFTransformation(*args, **kwargs):
    # TODO: Distribution transformations. Write the implementation here, then set its status to READY in
    # registry.json and add a rule for it in rules.json and Rule.ipynb (step 8).
    raise NotImplementedError("EmpiricalCDFTransformation: TODO (not implemented yet)")
