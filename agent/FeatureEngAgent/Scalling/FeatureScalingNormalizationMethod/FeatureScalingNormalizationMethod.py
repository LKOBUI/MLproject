"""
Feature scaling — normalization methods (input: complete DataFrame)

| API             | Formula                                  | Output range | sklearn       |
|-----------------|------------------------------------------|--------------|---------------|
| MinMaxScaling   | X' = (X - X_min) / (X_max - X_min)       | [0, 1]       | MinMaxScaler  |
| MaxAbsScaling   | X' = X / max(|X|)                        | [-1, 1]      | MaxAbsScaler  |

Only numeric columns are scaled; other columns are returned unchanged.
Binary (0/1) columns are skipped by default. Each API returns
(scaled DataFrame copy, fitted scaler) — use scaler.transform() on test data.
Fit on training data only to avoid leakage.
"""

import pandas as pd
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler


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
    const = [c for c in cols if before[c].nunique(dropna=True) <= 1]
    if const:
        print(f"Note: constant column(s) {const} cannot be scaled meaningfully.")
    return rep


def _apply(scaler, df, cols, title):
    out = df.copy()
    out[cols] = scaler.fit_transform(df[cols])      # NaNs are ignored in fit and kept
    scaling_report(df, out, cols, title)
    return out, scaler


def MinMaxScaling(df, columns=None, exclude=None, feature_range=(0, 1), skip_binary=True):
    """
    Min-Max scaling: X' = (X - X_min) / (X_max - X_min) * (b - a) + a
    Sensitive to outliers (one extreme value squeezes all others).

    Returns (scaled DataFrame, fitted MinMaxScaler)
    """
    cols = select_columns(df, columns, exclude, skip_binary)
    return _apply(MinMaxScaler(feature_range=feature_range), df, cols,
                  f"Min-Max Scaling (range {feature_range})")


def MaxAbsScaling(df, columns=None, exclude=None, skip_binary=True):
    """
    Max-Absolute scaling: X' = X / max(|X|), range [-1, 1].
    Does not shift/center the data, so zeros stay zero (good for sparse data).

    Returns (scaled DataFrame, fitted MaxAbsScaler)
    """
    cols = select_columns(df, columns, exclude, skip_binary)
    return _apply(MaxAbsScaler(), df, cols, "Max-Absolute Scaling")
