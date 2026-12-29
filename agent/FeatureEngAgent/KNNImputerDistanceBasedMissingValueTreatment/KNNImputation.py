"""
KNN imputation with sklearn.impute.KNNImputer

KNN imputer: distance-based missing value treatment (its own folder, moved from
MissingValueTreatmentMethods/KNNImputer/). The distance between rows depends on the scale of
each column, so KNN imputation needs feature scaling / normalization, which is not done yet when
the missing values are treated. The pipeline keeps it on hold until a rule adds it to planner.json.

Each missing value is filled with the (weighted) mean of that column in the
k most similar rows. The distance between two rows uses only the columns that
both rows have observed.

This tool only fills missing values. It does not scale, round or save the data:
scaling is a separate step, and the caller decides what to do with the result.
Only numeric columns are used and imputed; other columns are returned unchanged.

APIs
----
KNNImputation(df, n_neighbors=5, weights="uniform", metric="nan_euclidean")
    Returns the DataFrame with the numeric missing values filled.
EvaluateKNNImputation(df, n_neighbors=(1, 3, 5, 7, 10, 15), weights, metric)
    Hides some observed values, imputes them and reports RMSE/MAE per k
    (helps choose k). Nothing is changed or saved.

metric
------
sklearn's KNNImputer has one built-in distance: "nan_euclidean".
Any other distance must be passed as a function f(x, y, missing_values=np.nan, **kw)
that returns one number and ignores the coordinates where x or y is NaN.
"""

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

WEIGHTS = ("uniform", "distance")


def _check(df, n_neighbors, weights, metric):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if weights not in WEIGHTS and not callable(weights):
        raise ValueError(f"weights must be one of {list(WEIGHTS)} or a function")
    if isinstance(metric, str) and metric != "nan_euclidean":
        raise ValueError(f"metric '{metric}' is not available in sklearn's KNNImputer. "
                         "Use 'nan_euclidean' or pass a distance function (see module help).")
    if not isinstance(metric, str) and not callable(metric):
        raise ValueError("metric must be 'nan_euclidean' or a function")
    if not isinstance(n_neighbors, (int, np.integer)) or n_neighbors < 1:
        raise ValueError("n_neighbors must be a whole number >= 1")


def _numeric_columns(df):
    """Numeric columns that have at least one value (an empty column cannot be imputed)."""
    num = df.select_dtypes("number").columns
    return [c for c in num if df[c].notna().any()]


def _impute(X, n_neighbors, weights, metric):
    """Impute a numeric DataFrame X; returns a DataFrame with the same index and columns."""
    imputer = KNNImputer(n_neighbors=n_neighbors, weights=weights, metric=metric,
                         keep_empty_features=True)
    return pd.DataFrame(imputer.fit_transform(X), index=X.index, columns=X.columns)


def KNNImputation(df, n_neighbors=5, weights="uniform", metric="nan_euclidean"):
    """
    Parameters
    ----------
    df : DataFrame
        The data to fill. Leave out columns that must not be used or filled (e.g. the target).
    n_neighbors : int
        k, the number of similar rows whose values are averaged.
    weights : 'uniform' | 'distance' | function
        'uniform'  -> plain mean of the k neighbours
        'distance' -> closer neighbours count more
    metric : 'nan_euclidean' | function
        How the distance between two rows is measured.

    Returns
    -------
    DataFrame
        A copy of df with the missing values of its numeric columns filled.
    """
    _check(df, n_neighbors, weights, metric)
    num_cols = _numeric_columns(df)
    miss_num = [c for c in num_cols if df[c].isna().any()]
    miss_other = [c for c in df.columns if c not in num_cols and df[c].isna().any()]

    name = metric if isinstance(metric, str) else getattr(metric, "__name__", "custom")
    print(f"\n=== KNN imputation (k={n_neighbors}, weights='{weights}', metric={name}) ===")
    if miss_other:
        print(f"Not imputed (not numeric, or no values at all): {miss_other}")
    if not miss_num:
        print("No missing values in numeric columns: nothing to impute.")
        return df.copy()
    n_rows_known = int(df[num_cols].notna().any(axis=1).sum())
    if n_neighbors > n_rows_known - 1:
        raise ValueError(f"n_neighbors={n_neighbors} is too large for {n_rows_known} rows")

    out = df.copy()
    out[num_cols] = _impute(df[num_cols], n_neighbors, weights, metric)

    print(f"Columns imputed: {miss_num}")
    print(f"Missing cells: {int(df[miss_num].isna().sum().sum())} -> "
          f"{int(out[miss_num].isna().sum().sum())}")
    return out


def EvaluateKNNImputation(df, n_neighbors=(1, 3, 5, 7, 10, 15), weights="uniform",
                          metric="nan_euclidean", mask_fraction=0.1, random_state=0):
    """
    Choose k: hide `mask_fraction` of the OBSERVED numeric values, impute them with each k
    and compare with the true values. Column-mean imputation is shown as a baseline.

    The errors are divided by each column's standard deviation, so a column with large
    units does not dominate the score (the data itself is not scaled).
    Returns a DataFrame (one row per k) sorted by RMSE; nothing is changed or saved.
    """
    _check(df, 1, weights, metric)
    X = df[_numeric_columns(df)]
    rng = np.random.default_rng(random_state)

    observed = X.notna().to_numpy()
    mask = observed & (rng.random(X.shape) < mask_fraction)
    if mask.sum() == 0:
        raise ValueError("Nothing to mask: increase mask_fraction.")
    X_masked = X.mask(mask)

    sd = X.std().replace(0, 1).to_numpy()
    truth = X.to_numpy()[mask]
    col_sd = np.broadcast_to(sd, X.shape)[mask]

    def score(filled):
        err = (filled.to_numpy()[mask] - truth) / col_sd
        return float(np.sqrt(np.mean(err ** 2))), float(np.mean(np.abs(err)))

    rows = [{"method": "mean imputation (baseline)", "k": np.nan,
             **dict(zip(["RMSE (std units)", "MAE (std units)"],
                        score(X_masked.fillna(X_masked.mean()))))}]
    for k in n_neighbors:
        if k >= len(df):
            continue
        r, m = score(_impute(X_masked, k, weights, metric))
        rows.append({"method": f"KNNImputer k={k}", "k": k,
                     "RMSE (std units)": r, "MAE (std units)": m})
    res = pd.DataFrame(rows).sort_values("RMSE (std units)").reset_index(drop=True)

    print(f"\n=== KNN imputation evaluation: {int(mask.sum())} observed values hidden "
          f"({mask_fraction:.0%}), weights='{weights}' ===")
    print(res.round(4).to_string(index=False))
    best = res.dropna(subset=["k"]).iloc[0]
    print(f"Best k: {int(best['k'])}")
    return res
