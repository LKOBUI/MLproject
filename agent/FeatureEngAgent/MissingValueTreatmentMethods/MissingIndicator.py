"""
Missing indicator features: for each chosen column, add a 0/1 column that is 1
where the value was missing. The model can then learn whether "missing" itself
carries information (useful when values may be missing not at random).

APIs
----
MissingIndicator(df, columns=None, suffix="_missing", fitted=None)   TODO

Planned
-------
Run before imputation, so the indicator records the original NaNs.
columns=None -> the columns that have NaN in the train rows; fitted= keeps the
same indicator columns for the test rows, even where test has no NaN.
Returns (DataFrame with the new columns, fitted dict).
"""


def MissingIndicator(df, columns=None, suffix="_missing", fitted=None):
    # TODO: add <column><suffix> = 1 where the value is missing, 0 otherwise.
    raise NotImplementedError("TODO: MissingIndicator")
