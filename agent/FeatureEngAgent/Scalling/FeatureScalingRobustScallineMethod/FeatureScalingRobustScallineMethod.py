"""
Feature scaling — robust scaling (input: complete DataFrame)

RobustScaling:  X' = (X - median) / IQR,   IQR = Q3 - Q1   (sklearn RobustScaler)

Uses the median and inter-quartile range instead of mean and std, so outliers have
little influence on the scaling. Outliers themselves are NOT removed — they stay
large after scaling.

Only numeric columns are scaled; binary (0/1) columns are skipped by default.
Returns (scaled DataFrame copy, fitted RobustScaler) — use scaler.transform() on test data.
"""

import pandas as pd
from sklearn.preprocessing import RobustScaler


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


def RobustScaling(df, columns=None, exclude=None, quantile_range=(25.0, 75.0),
                  with_centering=True, with_scaling=True, skip_binary=True):
    """
    Parameters
    ----------
    df : DataFrame (complete dataset)
    columns / exclude : choose columns (default: all numeric, non-binary)
    quantile_range : (q_low, q_high) used for the spread, default IQR (25, 75)
    with_centering : subtract the median
    with_scaling : divide by the quantile range

    Returns (scaled DataFrame, fitted RobustScaler)
    """
    cols = select_columns(df, columns, exclude, skip_binary)
    scaler = RobustScaler(quantile_range=quantile_range, with_centering=with_centering,
                          with_scaling=with_scaling)
    out = df.copy()
    out[cols] = scaler.fit_transform(df[cols])

    q_lo, q_hi = quantile_range[0] / 100, quantile_range[1] / 100
    print(f"\n=== Robust Scaling (median / IQR {quantile_range}) ===")
    print(f"Scaled columns ({len(cols)}): {cols}")
    rep = pd.DataFrame({
        "median_before": df[cols].median(),
        "IQR_before": df[cols].quantile(q_hi) - df[cols].quantile(q_lo),
        "min_before": df[cols].min(), "max_before": df[cols].max(),
        "median_after": out[cols].median(),
        "IQR_after": out[cols].quantile(q_hi) - out[cols].quantile(q_lo),
        "min_after": out[cols].min(), "max_after": out[cols].max(),
    })
    print(rep.round(4).to_string())
    zero_iqr = rep.index[rep["IQR_before"] == 0].tolist()
    if zero_iqr:
        print(f"Note: {zero_iqr} have IQR = 0 (only centered, not scaled).")
    return out, scaler
