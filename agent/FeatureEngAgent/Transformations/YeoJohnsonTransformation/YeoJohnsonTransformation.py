"""
YeoJohnsonTransformation  (Power transformation supporting zero and negative values)

Status: TODO (not implemented yet). See TODO.md in this folder.
Python API: scipy.stats.yeojohnson() / sklearn.preprocessing.PowerTransformer(method="yeo-johnson")

Source: "Feature transformation Rule.txt", section 3.6 "Yeo-Johnson: TODO" and the target
variable transformations table. Until it exists, a column with values <= 0 is not
transformed by Box-Cox (it is listed under planner.json transformation.not_eligible).
"""

STATUS = "TODO"


def YeoJohnsonTransformation(*args, **kwargs):
    # TODO: lambda per variable on train rows only, apply the same lambda to test rows,
    # then validate with TransformationsStatisticalValidation.py like Box-Cox.
    raise NotImplementedError("YeoJohnsonTransformation: TODO")
