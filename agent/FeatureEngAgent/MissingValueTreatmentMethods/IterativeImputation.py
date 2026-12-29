"""
Iterative imputation (MICE: Multiple Imputation by Chained Equations).
Each column with missing values is modelled from the other columns, in rounds,
until the filled values settle. Multiple imputation repeats this to create
several completed datasets and pools the results.

APIs
----
IterativeImputation(df, columns=None, estimator="BayesianRidge", max_iter=10,
                    n_imputations=1, random_state=42, fitted=None)   TODO

Planned
-------
sklearn.impute.IterativeImputer (needs `from sklearn.experimental import
enable_iterative_imputer`) for single imputation, or statsmodels.imputation.mice
for multiple imputation with pooled estimates. Fit on train rows and apply to
test rows with fitted=.
"""


def IterativeImputation(df, columns=None, estimator="BayesianRidge", max_iter=10,
                        n_imputations=1, random_state=42, fitted=None):
    # TODO: MICE / iterative imputation. Fit on train rows, apply to test rows
    #       with fitted=. Return (filled DataFrame, fitted dict).
    raise NotImplementedError("TODO: IterativeImputation")
