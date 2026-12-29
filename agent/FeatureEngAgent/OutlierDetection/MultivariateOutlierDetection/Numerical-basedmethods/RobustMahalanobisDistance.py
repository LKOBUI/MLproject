"""
Robust Mahalanobis Distance (Outliear.txt, multivariate numerical method 2) — sklearn.covariance.MinCovDet.

The ordinary Mahalanobis distance uses the mean and covariance of all rows, which outliers
pull towards themselves (masking). MinCovDet (Minimum Covariance Determinant) estimates them
from the most central subset of rows instead. Rule: robust D² > χ²(p, 1 - alpha).
No scaling needed (the distance is scale invariant).
"""
import os
import sys

import pandas as pd
from scipy import stats
from sklearn.covariance import MinCovDet

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _multivariate_common import report, select_numeric  # noqa: E402


def RobustMahalanobisDistance(df, columns=None, alpha=0.025, support_fraction=None,
                              random_state=42, min_unique=10, model=None):
    """Returns dict: outliers [rows], distance_sq (Series), cutoff_D2, model, records."""
    X, dropped = select_numeric(df, columns, min_unique, model)
    if model is None:
        mcd = MinCovDet(support_fraction=support_fraction, random_state=random_state).fit(X.values)
        cutoff = float(stats.chi2.ppf(1 - alpha, df=X.shape[1]))
        model = {"method": "RobustMahalanobisDistance", "columns": list(X.columns),
                 "estimator": mcd, "cutoff_D2": cutoff, "alpha": alpha}
    d2 = pd.Series(model["estimator"].mahalanobis(X.values), index=X.index)
    mask = d2 > model["cutoff_D2"]
    idx, records = report("Robust Mahalanobis Distance (MCD)",
                          f"robust D² > χ²({X.shape[1]}, {1 - model['alpha']}) = {model['cutoff_D2']:.3f}",
                          mask, d2, dropped)
    return {"outliers": idx, "distance_sq": d2, "cutoff_D2": model["cutoff_D2"],
            "model": model, "records": records}
