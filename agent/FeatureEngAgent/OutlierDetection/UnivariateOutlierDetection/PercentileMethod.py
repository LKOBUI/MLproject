"""
Percentile Method (Outliear.txt, univariate method 5) — np.percentile().

Flag values below the `lower` percentile or above the `upper` percentile (default 1 and 99).
Note: by construction this flags about (lower + 100 - upper)% of the training rows even when
the data has no real outliers; use it as a trimming / screening rule.
Score = distance beyond the nearest bound, in units of (upper bound - lower bound).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _univariate_common import report, select_continuous  # noqa: E402


def PercentileMethod(df, columns=None, lower=1.0, upper=99.0, min_unique=10, fitted=None):
    """Returns dict: outliers, scores, bounds, fitted (apply to test data), records."""
    X, _ = select_continuous(df, columns, min_unique, fitted)
    if fitted is None:
        lo, hi = {}, {}
        for c in X.columns:
            lo[c], hi[c] = np.percentile(X[c].dropna().values, [lower, upper])
        fitted = {"method": "PercentileMethod", "columns": list(X.columns),
                  "lower_pct": lower, "upper_pct": upper, "low": lo, "high": hi}
    lo, hi = pd.Series(fitted["low"]), pd.Series(fitted["high"])
    width = (hi - lo).replace(0, np.nan)
    scores = ((X - hi).clip(lower=0) + (lo - X).clip(lower=0)) / width
    flags = (X < lo) | (X > hi)
    bounds = pd.DataFrame({f"P{fitted['lower_pct']:g}": lo, f"P{fitted['upper_pct']:g}": hi})
    print("\nPercentile bounds:")
    print(bounds.round(4).to_string())
    out, records = report("Percentile Method",
                          f"x < P{fitted['lower_pct']:g} or x > P{fitted['upper_pct']:g}",
                          X, flags, scores)
    return {"outliers": out, "scores": scores, "bounds": bounds, "fitted": fitted,
            "records": records}
