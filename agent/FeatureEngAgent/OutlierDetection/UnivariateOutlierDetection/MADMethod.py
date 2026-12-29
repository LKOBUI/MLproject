"""
MAD Method (Outliear.txt, univariate method 6) — scipy.stats.median_abs_deviation().

score = (x - median) / MAD_n, where MAD_n = median_abs_deviation(x, scale="normal")
(= 1.4826 · MAD, a robust estimate of the standard deviation). Rule: |score| > 3.
Columns with MAD = 0 (more than half the values identical) are skipped.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _univariate_common import report, select_continuous  # noqa: E402


def MADMethod(df, columns=None, threshold=3.0, min_unique=10, fitted=None):
    """Returns dict: outliers, scores, fitted (median and MAD_n per column), records."""
    X, _ = select_continuous(df, columns, min_unique, fitted)
    if fitted is None:
        med = X.median()
        mad = X.apply(lambda s: stats.median_abs_deviation(s, scale="normal", nan_policy="omit"))
        fitted = {"method": "MADMethod", "columns": list(X.columns), "threshold": threshold,
                  "median": med.to_dict(), "mad_n": mad.to_dict()}
    med, mad = pd.Series(fitted["median"]), pd.Series(fitted["mad_n"])
    zero = mad[mad == 0].index.tolist()
    if zero:
        print(f"MAD = 0 for {zero}: score undefined, columns skipped.")
    scores = (X - med) / mad.replace(0, np.nan)
    flags = scores.abs() > fitted["threshold"]
    out, records = report("MAD Method", f"|x - median| / MAD_n > {fitted['threshold']}",
                          X, flags, scores)
    return {"outliers": out, "scores": scores, "fitted": fitted, "records": records}
