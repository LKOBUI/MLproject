"""
k-Prototypes (Outliear.txt, multivariate mixed-type method 2) — kmodes.kprototypes.KPrototypes.

Clusters rows on numerical + categorical columns together. Each row's outlier score is its
k-prototypes distance to its own cluster prototype:
    squared Euclidean distance on the standardized numerical columns
    + gamma · number of categorical columns that differ from the cluster mode
Rule: score > threshold ("chi2" = moment-matched chi-square cut-off at alpha 0.01, see _multivariate_common.py;
"robust" = median + 3·MAD_n; or a percentile).
Integer columns with at most `min_unique` values are treated as categorical (note 3).
Needs the kmodes package: pip install kmodes
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _multivariate_common import report, score_threshold, select_mixed  # noqa: E402


def KPrototypesDetection(df, columns=None, n_clusters=3, gamma=None, threshold="chi2",
                         min_unique=10, random_state=42, alpha=0.01):
    """Returns dict: outliers [rows], score (Series), labels (Series), gamma, records."""
    try:
        from kmodes.kprototypes import KPrototypes
    except ImportError as e:
        raise ImportError("k-Prototypes needs the kmodes package: pip install kmodes") from e

    data, num, cat, dropped = select_mixed(df, columns, min_unique)
    if not num or not cat:
        raise ValueError(f"k-Prototypes needs numerical and categorical columns (numerical={num}, "
                         f"categorical={cat}).")
    Z = (data[num] - data[num].mean()) / data[num].std(ddof=0).replace(0, 1)
    C = data[cat].astype(str)
    arr = np.column_stack([Z.values, C.values]).astype(object)
    kp = KPrototypes(n_clusters=n_clusters, init="Cao", gamma=gamma, random_state=random_state)
    labels = pd.Series(kp.fit_predict(arr, categorical=list(range(len(num), len(num) + len(cat)))),
                       index=data.index)
    g = float(kp.gamma)
    score = pd.Series(0.0, index=data.index)
    for lab in labels.unique():
        rows = labels.index[labels == lab]
        center = Z.loc[rows].mean()
        mode = C.loc[rows].mode().iloc[0]
        score[rows] = ((Z.loc[rows] - center) ** 2).sum(axis=1) + g * (C.loc[rows] != mode).sum(axis=1)
    thr = score_threshold(score.values, threshold, alpha)
    mask = score > thr
    print(f"Numerical: {num}\nCategorical: {cat}\nClusters: {n_clusters}, gamma = {g:.4g}")
    idx, records = report("k-Prototypes", f"distance to prototype > {thr:.4g} ({threshold})",
                          mask, score, dropped)
    return {"outliers": idx, "score": score, "labels": labels, "gamma": g, "records": records}
