"""
KNN imputation with sklearn.impute.KNNImputer

Each missing value is filled with the (weighted) mean of that column in the k most
similar rows. Similarity uses a NaN-aware Euclidean distance over the columns
that both rows have observed.

Because distance depends on the units of each column, numeric columns are scaled
(z-score by default) before imputing and converted back afterwards.
Only numeric columns are imputed; non-numeric columns are kept unchanged.

APIs
----
KNNImputation(data, n_neighbors=5, ...)   one copy per k:
                                          <dataset name>_KNNImputer_k<k>.<original extension>
EvaluateKNNImputation(data, ...)          hide some observed values, impute them and
                                          report RMSE/MAE per k (helps choose k)
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset_io import load_dataset, save_dataset  # noqa: E402

_SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler}


def _impute(X, k, weights, scale):
    """Impute a numeric DataFrame X; returns a DataFrame with the same index/columns."""
    if scale:
        scaler = _SCALERS[scale]()
        Z = scaler.fit_transform(X)                    # NaNs ignored in fit, kept in output
        Z = KNNImputer(n_neighbors=k, weights=weights).fit_transform(Z)
        Z = scaler.inverse_transform(Z)
    else:
        Z = KNNImputer(n_neighbors=k, weights=weights).fit_transform(X)
    return pd.DataFrame(Z, index=X.index, columns=X.columns)


def _numeric_setup(df):
    num_cols = df.select_dtypes("number").columns.tolist()
    all_nan = [c for c in num_cols if df[c].isna().all()]
    num_cols = [c for c in num_cols if c not in all_nan]
    miss_num = [c for c in num_cols if df[c].isna().any()]
    miss_other = [c for c in df.columns
                  if c not in num_cols and c not in all_nan and df[c].isna().any()]
    return num_cols, miss_num, miss_other, all_nan


def KNNImputation(data, n_neighbors=5, weights="uniform", scale="standard",
                  round_integers=True, dataset_name=None, fmt="csv", out_dir=None):
    """
    Parameters
    ----------
    data : str (file path) or DataFrame
    n_neighbors : int or list of int   k; a list creates one copy per k
    weights : 'uniform' (plain mean of neighbours) or 'distance' (closer rows count more)
    scale : 'standard' | 'minmax' | None   scaling applied before the distance computation
    round_integers : round imputed values in columns whose observed values are whole numbers
    dataset_name, fmt, out_dir : see dataset_io.load_dataset

    Returns
    -------
    dict {method_name: {"data": DataFrame, "path": saved file path, "k": int}}
    """
    if weights not in ("uniform", "distance"):
        raise ValueError("weights must be 'uniform' or 'distance'")
    if scale is not None and scale not in _SCALERS:
        raise ValueError(f"scale must be one of {list(_SCALERS)} or None")

    df, meta = load_dataset(data, dataset_name, fmt, out_dir)
    ks = [n_neighbors] if isinstance(n_neighbors, int) else list(n_neighbors)
    num_cols, miss_num, miss_other, all_nan = _numeric_setup(df)

    print(f"Dataset '{meta['name']}' shape {df.shape}, missing cells {int(df.isna().sum().sum())}")
    print(f"Numeric columns used for distance: {num_cols}")
    print(f"Numeric columns imputed: {miss_num if miss_num else 'none'}")
    if miss_other:
        print(f"Non-numeric columns with missing values NOT imputed: {miss_other} "
              "(encode them first or use mode imputation)")
    if all_nan:
        print(f"Entirely empty numeric columns skipped: {all_nan}")
    if not miss_num:
        print("No missing values in numeric columns — nothing to impute.")
        return {}

    integer_like = [c for c in miss_num
                    if np.all(np.mod(df[c].dropna(), 1) == 0)] if round_integers else []
    complete_rows = int(df[num_cols].notna().all(axis=1).sum())
    print(f"Rows complete in all numeric columns: {complete_rows} of {len(df)}")

    results = {}
    for k in ks:
        if k < 1 or k >= len(df):
            raise ValueError(f"n_neighbors={k} must be between 1 and {len(df) - 1}")
        method = f"KNNImputer_k{k}"
        out = df.copy()
        out[num_cols] = _impute(df[num_cols], k, weights, scale)
        for c in integer_like:
            out[c] = out[c].round()

        print(f"\n--- {method} (weights='{weights}', scale={scale}) ---")
        print(f"Missing cells: {int(df.isna().sum().sum())} -> {int(out.isna().sum().sum())}")
        comp = pd.DataFrame({
            "missing": df[miss_num].isna().sum(),
            "mean_before": df[miss_num].mean(), "mean_after": out[miss_num].mean(),
            "std_before": df[miss_num].std(), "std_after": out[miss_num].std(),
        })
        print(comp.round(4).to_string())
        results[method] = {"data": out, "path": save_dataset(out, meta, method), "k": k}
    return results


def EvaluateKNNImputation(data, n_neighbors=(1, 3, 5, 7, 10, 15), weights="uniform",
                          scale="standard", mask_fraction=0.1, random_state=0):
    """
    Choose k: hide `mask_fraction` of the OBSERVED numeric values, impute them with each k
    and compare with the true values. Also reports column-mean imputation as a baseline.

    RMSE/MAE are computed on standardized values so columns with large units do not dominate.
    Returns a DataFrame (one row per k) sorted by RMSE; nothing is saved.
    """
    df, _ = load_dataset(data)
    num_cols, _, _, _ = _numeric_setup(df)
    X = df[num_cols]
    rng = np.random.default_rng(random_state)

    observed = X.notna().to_numpy()
    mask = observed & (rng.random(X.shape) < mask_fraction)
    if mask.sum() == 0:
        raise ValueError("Nothing to mask — increase mask_fraction.")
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
        r, m = score(_impute(X_masked, k, weights, scale))
        rows.append({"method": f"KNNImputer k={k}", "k": k,
                     "RMSE (std units)": r, "MAE (std units)": m})
    res = pd.DataFrame(rows).sort_values("RMSE (std units)").reset_index(drop=True)

    print(f"\n=== KNN Imputation evaluation: {int(mask.sum())} observed values hidden "
          f"({mask_fraction:.0%}), weights='{weights}', scale={scale} ===")
    print(res.round(4).to_string(index=False))
    best = res.dropna(subset=["k"]).iloc[0]
    print(f"Best k: {int(best['k'])}")
    return res
