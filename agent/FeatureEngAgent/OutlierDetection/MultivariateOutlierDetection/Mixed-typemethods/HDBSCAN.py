"""
HDBSCAN (Outliear.txt, multivariate mixed-type method 3) — hdbscan.HDBSCAN with suitable
mixed-distance input.

Density-based clustering that, unlike DBSCAN, needs no eps. Rows that join no cluster get
label -1 -> outlier.
Input:
  - distance_matrix (n×n, precomputed, e.g. Gower distance) -> metric="precomputed"
    (this is the "suitable mixed-distance input"; Gower is still TODO in GowerDistance.py)
  - otherwise: standardized continuous columns + one-hot encoded categorical columns
    (a simple stand-in for a mixed distance; a warning is printed when categoricals are used)
Uses the `hdbscan` package when installed (score = GLOSH outlier_scores_); otherwise
sklearn.cluster.HDBSCAN, the same algorithm (score = 1 - membership probability).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _multivariate_common import report, select_mixed  # noqa: E402


def HDBSCANDetection(df, columns=None, distance_matrix=None, min_cluster_size=5,
                     min_samples=None, min_unique=10):
    """Returns dict: outliers [rows], score (Series), labels (Series), backend, records."""
    try:
        import hdbscan
        backend = "hdbscan"
    except ImportError:
        from sklearn.cluster import HDBSCAN as SkHDBSCAN
        backend = "sklearn.cluster.HDBSCAN"
    print(f"Backend: {backend}")

    if distance_matrix is not None:
        D = np.asarray(distance_matrix, dtype=float)
        index = pd.DataFrame(df).index
        dropped, metric = 0, "precomputed"
    else:
        data, num, cat, dropped = select_mixed(df, columns, min_unique)
        parts = []
        if num:
            parts.append((data[num] - data[num].mean()) / data[num].std(ddof=0).replace(0, 1))
        if cat:
            print(f"Warning: categorical columns {cat} are one-hot encoded (Euclidean). For a "
                  "true mixed distance pass a Gower distance matrix as distance_matrix.")
            parts.append(pd.get_dummies(data[cat].astype(str), dtype=float))
        D = pd.concat(parts, axis=1).values
        index, metric = data.index, "euclidean"

    if backend == "hdbscan":
        cl = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples,
                             metric=metric).fit(D)
        score = pd.Series(cl.outlier_scores_, index=index)
    else:
        cl = SkHDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples,
                       metric=metric).fit(D)
        score = pd.Series(1 - cl.probabilities_, index=index)
    labels = pd.Series(cl.labels_, index=index)
    print(f"Clusters found: {len(set(labels) - {-1})}")
    idx, records = report("HDBSCAN", f"noise label = -1 (min_cluster_size={min_cluster_size})",
                          labels == -1, score, dropped)
    return {"outliers": idx, "score": score, "labels": labels, "backend": backend,
            "records": records}
