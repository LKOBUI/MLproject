"""
k-Nearest Neighbors Distance (Outliear.txt, multivariate numerical method 9) — sklearn.neighbors.NearestNeighbors.

Score = distance from each row to its k-th nearest neighbour (standardized columns).
Isolated rows have a large k-NN distance.
Rule: distance > threshold ("chi2" = moment-matched chi-square cut-off at alpha 0.01, see _multivariate_common.py;
"robust" = median + 3·MAD_n; or a percentile).
For new rows the distance is measured to the training rows.
"""
import os
import sys

import pandas as pd
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _multivariate_common import (fit_scaler, report, score_threshold,  # noqa: E402
                                  select_numeric, transform)


def KNNDistanceDetection(df, columns=None, k=5, threshold="chi2", scale=True,
                         min_unique=10, model=None, alpha=0.01):
    """Returns dict: outliers [rows], knn_distance (Series), model, records."""
    X, dropped = select_numeric(df, columns, min_unique, model)
    if model is None:
        scaler = fit_scaler(X, scale)
        Z = transform(X, scaler)
        nn = NearestNeighbors(n_neighbors=k + 1).fit(Z)
        d = nn.kneighbors(Z)[0][:, k]                   # position 0 is the row itself
        model = {"method": "KNNDistanceDetection", "columns": list(X.columns), "scaler": scaler,
                 "estimator": nn, "k": k, "threshold": score_threshold(d, threshold, alpha),
                 "rule": threshold}
        dist = pd.Series(d, index=X.index)
    else:
        Z = transform(X, model["scaler"])
        dist = pd.Series(model["estimator"].kneighbors(Z, n_neighbors=model["k"])[0][:, -1],
                         index=X.index)
    mask = dist > model["threshold"]
    idx, records = report("k-Nearest Neighbors Distance",
                          f"{model['k']}-NN distance > {model['threshold']:.4g} ({model['rule']})",
                          mask, dist, dropped)
    return {"outliers": idx, "knn_distance": dist, "model": model, "records": records}
