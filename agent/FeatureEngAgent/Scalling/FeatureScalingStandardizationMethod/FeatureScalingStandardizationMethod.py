"""
Feature scaling — standardization methods (input: complete DataFrame)

| API                        | Formula                              | Result                 |
|----------------------------|--------------------------------------|------------------------|
| ZScoreStandardization      | X' = (X - μ) / σ   (StandardScaler)  | mean 0, std 1          |
| MeanNormalization          | X' = (X - μ) / (X_max - X_min)       | mean 0, range ≈ [-1,1] |
| StandardDeviationScaling   | X' = X / σ                           | std 1, mean not 0      |

σ is the population standard deviation (ddof=0), as in sklearn's StandardScaler.
Only numeric columns are scaled; binary (0/1) columns are skipped by default.
Each API returns (scaled DataFrame copy, fitted scaler or parameters) so the same
transformation can be applied to test data: transform_with_params(test_df, params).
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def select_columns(df, columns=None, exclude=None, skip_binary=True):
    """Numeric columns to scale (bool and, optionally, 0/1 columns excluded)."""
    if columns is not None:
        cols = [columns] if isinstance(columns, str) else list(columns)
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"Columns not found: {missing}")
    else:
        cols = df.select_dtypes("number").columns.tolist()
        if skip_binary:
            cols = [c for c in cols if not set(df[c].dropna().unique()) <= {0, 1}]
    if exclude:
        cols = [c for c in cols if c not in set(exclude)]
    if not cols:
        raise ValueError("No numeric columns to scale.")
    return cols


def scaling_report(before, after, cols, title):
    print(f"\n=== {title} ===")
    print(f"Scaled columns ({len(cols)}): {cols}")
    rep = pd.DataFrame({
        "min_before": before[cols].min(), "max_before": before[cols].max(),
        "mean_before": before[cols].mean(), "std_before": before[cols].std(ddof=0),
        "min_after": after[cols].min(), "max_after": after[cols].max(),
        "mean_after": after[cols].mean(), "std_after": after[cols].std(ddof=0),
    })
    print(rep.round(4).to_string())
    return rep


# ---------------------------------------------------------------------- #
def ZScoreStandardization(df, columns=None, exclude=None, skip_binary=True):
    """
    Z-score: X' = (X - μ) / σ  (sklearn StandardScaler). Mean 0, std 1.
    Assumes roughly symmetric data; still sensitive to outliers through μ and σ.

    Returns (scaled DataFrame, fitted StandardScaler)
    """
    cols = select_columns(df, columns, exclude, skip_binary)
    scaler = StandardScaler()
    out = df.copy()
    out[cols] = scaler.fit_transform(df[cols])
    scaling_report(df, out, cols, "Z-Score Standardization (StandardScaler)")
    return out, scaler


def MeanNormalization(df, columns=None, exclude=None, skip_binary=True):
    """
    Mean normalization: X' = (X - μ) / (X_max - X_min). Mean 0, values within [-1, 1].
    Constant columns (range 0) are set to 0.

    Returns (scaled DataFrame, params {"method", "mean", "range"})
    """
    cols = select_columns(df, columns, exclude, skip_binary)
    mu = df[cols].mean()
    rng = df[cols].max() - df[cols].min()
    const = rng.index[rng == 0].tolist()
    params = {"method": "mean_normalization", "mean": mu, "range": rng.replace(0, np.nan)}
    out = transform_with_params(df, params)
    if const:
        out[const] = 0.0
    scaling_report(df, out, cols, "Mean Normalization  X' = (X - μ) / (X_max - X_min)")
    if const:
        print(f"Note: constant column(s) {const} have range 0 and were set to 0.")
    return out, params


def StandardDeviationScaling(df, columns=None, exclude=None, skip_binary=True):
    """
    Standard deviation scaling: X' = X / σ. Std becomes 1; the mean is NOT centered,
    so zeros stay zero and the sign of values is kept.
    Constant columns (σ = 0) are left unchanged.

    Returns (scaled DataFrame, params {"method", "std"})
    """
    cols = select_columns(df, columns, exclude, skip_binary)
    sigma = df[cols].std(ddof=0)
    const = sigma.index[sigma == 0].tolist()
    params = {"method": "std_scaling", "std": sigma.replace(0, 1.0)}
    out = transform_with_params(df, params)
    scaling_report(df, out, cols, "Standard Deviation Scaling  X' = X / σ")
    if const:
        print(f"Note: constant column(s) {const} have σ = 0 and were left unchanged.")
    return out, params


def transform_with_params(df, params):
    """Apply MeanNormalization / StandardDeviationScaling params (fitted on train) to any df."""
    out = df.copy()
    if params["method"] == "mean_normalization":
        cols = list(params["mean"].index)
        out[cols] = (df[cols] - params["mean"]) / params["range"]
    elif params["method"] == "std_scaling":
        cols = list(params["std"].index)
        out[cols] = df[cols] / params["std"]
    else:
        raise ValueError(f"Unknown method {params['method']}")
    return out
