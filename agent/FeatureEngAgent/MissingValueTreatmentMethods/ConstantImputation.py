"""
Constant value imputation: fill missing values with a fixed value per column,
chosen from domain knowledge (e.g. 0, "Unknown", -1).

APIs
----
ConstantImputation(df, fill_values, columns=None, fitted=None)   TODO

Planned
-------
fill_values : dict {column: constant} or one constant for every column in `columns`.
Returns (filled DataFrame, fitted dict), like MeanMedianModeImputer, so the same
constants can be applied to the test rows with fitted=.
"""


def ConstantImputation(df, fill_values, columns=None, fitted=None):
    # TODO: Constant imputation (user/domain-knowledge constant per column,
    #       e.g. 0, "Unknown", -999). Return (filled DataFrame, fitted dict).
    raise NotImplementedError("TODO: ConstantImputation")
