"""
PCA-based Detection (Outliear.txt, multivariate numerical method 8) — sklearn.decomposition.PCA.

Standardize, keep the principal components that explain `n_components` of the variance
(default 95%), and reconstruct each row from them. Rows the main components cannot describe
have a large reconstruction error (squared prediction error, SPE / Q statistic).
Rule: SPE > threshold ("chi2" = moment-matched chi-square cut-off at alpha 0.01, see _multivariate_common.py;
"robust" = median + 3·MAD_n; or a percentile).
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _multivariate_common import (fit_scaler, report, score_threshold,  # noqa: E402
                                  select_numeric, transform)


def PCABasedDetection(df, columns=None, n_components=0.95, threshold="chi2",
                      scale=True, min_unique=10, model=None, alpha=0.01):
    """Returns dict: outliers [rows], spe (Series), model, records."""
    X, dropped = select_numeric(df, columns, min_unique, model)
    if model is None:
        scaler = fit_scaler(X, scale)
        Z = transform(X, scaler)
        pca = PCA(n_components=n_components).fit(Z)
        spe_train = ((Z - pca.inverse_transform(pca.transform(Z))) ** 2).sum(axis=1)
        model = {"method": "PCABasedDetection", "columns": list(X.columns), "scaler": scaler,
                 "estimator": pca, "threshold": score_threshold(spe_train, threshold, alpha),
                 "rule": threshold}
        print(f"Components kept: {pca.n_components_} of {X.shape[1]} "
              f"(explained variance {pca.explained_variance_ratio_.sum():.3f})")
    Z = transform(X, model["scaler"])
    pca = model["estimator"]
    spe = pd.Series(((Z - pca.inverse_transform(pca.transform(Z))) ** 2).sum(axis=1), index=X.index)
    mask = spe > model["threshold"]
    idx, records = report("PCA-based Detection",
                          f"SPE > {model['threshold']:.4g} ({model['rule']})", mask, spe, dropped)
    return {"outliers": idx, "spe": spe, "model": model, "records": records}
