"""
RollingStandardDeviation  (Time-series transformations)

Status: Not planned yet
Purpose: Measure volatility

Source: "Feature transformation Rule.txt", section "Types of statistical transformations".
Registered in PipelineGenerator/rules/registry.json with status "NOT PLANNED", so the pipeline never
calls it (G5) and lists it under planner.json transformation.skipped.
"""

STATUS = "NOT PLANNED"


def RollingStandardDeviation(*args, **kwargs):
    # NOT PLANNED: Time-series transformations. Write the implementation here, then set its status to READY in
    # registry.json and add a rule for it in rules.json and Rule.ipynb (step 8).
    raise NotImplementedError("RollingStandardDeviation: Not planned yet")
