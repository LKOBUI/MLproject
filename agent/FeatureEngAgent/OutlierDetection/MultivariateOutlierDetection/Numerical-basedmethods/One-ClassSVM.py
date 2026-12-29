"""
One-Class SVM (Outliear.txt, multivariate numerical method 6) — sklearn.svm.OneClassSVM.

Learns a boundary around the bulk of the data; rows outside it get predict == -1.
`nu` is an upper bound on the share of training rows treated as outliers (default 0.05).
Columns are standardized first (the RBF kernel is scale sensitive).
Score = -decision_function (higher = more outlying).
"""
import os
import sys

import pandas as pd
from sklearn.svm import OneClassSVM

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _multivariate_common import fit_scaler, report, select_numeric, transform  # noqa: E402


def OneClassSVMDetection(df, columns=None, nu=0.05, kernel="rbf", gamma="scale",
                         scale=True, min_unique=10, model=None):
    """Returns dict: outliers [rows], score (Series), model, records."""
    X, dropped = select_numeric(df, columns, min_unique, model)
    if model is None:
        scaler = fit_scaler(X, scale)
        est = OneClassSVM(nu=nu, kernel=kernel, gamma=gamma).fit(transform(X, scaler))
        model = {"method": "OneClassSVM", "columns": list(X.columns), "scaler": scaler,
                 "estimator": est, "nu": nu}
    Z = transform(X, model["scaler"])
    score = pd.Series(-model["estimator"].decision_function(Z), index=X.index)
    mask = pd.Series(model["estimator"].predict(Z) == -1, index=X.index)
    idx, records = report("One-Class SVM", f"predict == -1 (nu={model['nu']}, kernel={kernel})",
                          mask, score, dropped)
    return {"outliers": idx, "score": score, "model": model, "records": records}
