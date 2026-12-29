"""
Elliptic Envelope (Outliear.txt, multivariate numerical method 7) — sklearn.covariance.EllipticEnvelope.

Fits a robust Gaussian ellipse (MCD) and flags the `contamination` share of rows farthest
from it (predict == -1). Assumes roughly elliptical (Gaussian-like) data.
Score = robust squared Mahalanobis distance.
"""
import os
import sys

import pandas as pd
from sklearn.covariance import EllipticEnvelope

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _multivariate_common import report, select_numeric  # noqa: E402


def EllipticEnvelopeDetection(df, columns=None, contamination=0.05, random_state=42,
                              min_unique=10, model=None):
    """Returns dict: outliers [rows], distance_sq (Series), model, records."""
    X, dropped = select_numeric(df, columns, min_unique, model)
    if model is None:
        est = EllipticEnvelope(contamination=contamination, random_state=random_state).fit(X.values)
        model = {"method": "EllipticEnvelope", "columns": list(X.columns), "estimator": est,
                 "contamination": contamination}
    d2 = pd.Series(model["estimator"].mahalanobis(X.values), index=X.index)
    mask = pd.Series(model["estimator"].predict(X.values) == -1, index=X.index)
    idx, records = report("Elliptic Envelope",
                          f"predict == -1 (contamination={model['contamination']})",
                          mask, d2, dropped)
    return {"outliers": idx, "distance_sq": d2, "model": model, "records": records}
