"""
Shared helpers for the time-series outlier methods in this folder.

- Input: a pandas Series, or a DataFrame plus `column`. Give `time_column` to sort by time
  and use it as the index (note 5: temporal order matters).
- Missing values must be treated first; a series with NaN raises an error.
- Residual-based methods score residuals with a robust z-score:
      z = (r - median(r)) / MAD_n(r),  MAD_n = 1.4826·MAD.  Rule: |z| > 3.
- Every method returns `records` (row, value, score, method, threshold, decision; note 7).
"""
import numpy as np
import pandas as pd
from scipy import stats

RECORD_COLUMNS = ["row", "value", "score", "method", "threshold", "decision"]


def prepare_series(data, column=None, time_column=None):
    if isinstance(data, pd.Series):
        s = data.copy()
    else:
        df = pd.DataFrame(data)
        if column is None:
            raise ValueError("Give `column` when passing a DataFrame.")
        if time_column is not None:
            df = df.sort_values(time_column).set_index(time_column)
        s = df[column]
    s = pd.to_numeric(s, errors="raise").astype(float)
    if s.isna().any():
        raise ValueError(f"Series has {int(s.isna().sum())} missing values: treat them first.")
    return s


def robust_z(resid):
    r = pd.Series(resid)
    mad = stats.median_abs_deviation(r.dropna(), scale="normal")
    return (r - r.median()) / (mad if mad > 0 else np.nan)


def report(method, rule, series, mask, score):
    mask = mask.fillna(False).astype(bool)
    idx = mask.index[mask].tolist()
    print(f"\n=== {method} [{rule}] ===")
    print(f"Observations: {len(series)}, outliers: {len(idx)} ({100 * len(idx) / max(len(series), 1):.2f}%)")
    if idx:
        print("Row (value, score): " + ", ".join(f"{i} ({series[i]:.4g}, {score[i]:.3g})"
                                                 for i in idx[:30]) + (" ..." if len(idx) > 30 else ""))
    records = pd.DataFrame({"row": idx, "value": series[mask].values, "score": score[mask].values,
                            "method": method, "threshold": rule,
                            "decision": "flagged: investigate, not deleted"}, columns=RECORD_COLUMNS)
    return idx, records
