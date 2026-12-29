"""
SeasonalDifferencing  (Time-series transformations)

Status: Not planned yet
Purpose: Remove seasonal patterns

Source: "Feature transformation Rule.txt", section "Types of statistical transformations".
Registered in PipelineGenerator/rules/registry.json with status "NOT PLANNED", so the pipeline never
calls it (G5) and lists it under planner.json transformation.skipped.
"""

STATUS = "NOT PLANNED"


def SeasonalDifferencing(*args, **kwargs):
    # NOT PLANNED: Time-series transformations. Write the implementation here, then set its status to READY in
    # registry.json and add a rule for it in rules.json and Rule.ipynb (step 8).
    raise NotImplementedError("SeasonalDifferencing: Not planned yet")
