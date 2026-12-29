r"""
InteractionTransformation  (Mathematical transformations)

Status: Not planned yet
Python API / formula: \(x_1 \times x_2\)

Source: "Feature transformation Rule.txt", section "Types of statistical transformations".
Registered in PipelineGenerator/rules/registry.json with status "NOT PLANNED", so the pipeline never
calls it (G5) and lists it under planner.json transformation.skipped.
"""

STATUS = "NOT PLANNED"


def InteractionTransformation(*args, **kwargs):
    # NOT PLANNED: Mathematical transformations. Write the implementation here, then set its status to READY in
    # registry.json and add a rule for it in rules.json and Rule.ipynb (step 8).
    raise NotImplementedError("InteractionTransformation: Not planned yet")
