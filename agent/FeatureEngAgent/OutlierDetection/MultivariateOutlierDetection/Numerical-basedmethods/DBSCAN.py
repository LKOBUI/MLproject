"""
DBSCAN (Outliear.txt, multivariate numerical method 5) — sklearn.cluster.DBSCAN.

Rows that belong to no dense cluster get the noise label -1 -> outlier.
Columns are standardized first. min_samples defaults to max(5, 2·p).
eps=None picks eps automatically as the 95th percentile of each row's distance to its
min_samples-th nearest neighbour (a heuristic for the knee of the k-distance plot);
the chosen eps is printed. DBSCAN cannot score new rows, so there is no `model=` option.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _multivariate_common import fit_scaler, report, select_numeric, transform  # noqa: E402


def DBSCANDetection(df, columns=None, eps=None, min_samples=None, eps_percentile=95,
                    scale=True, min_unique=10):
    """Returns dict: outliers [rows], labels (Series), core_distance (Series), eps, min_samples, records."""
    X, dropped = select_numeric(df, columns, min_unique)
    Z = transform(X, fit_scaler(X, scale))
    min_samples = min_samples or max(5, 2 * X.shape[1])
    kdist = NearestNeighbors(n_neighbors=min_samples).fit(Z).kneighbors(Z)[0][:, -1]
    if eps is None:
        eps = float(np.percentile(kdist, eps_percentile))
        print(f"eps chosen automatically: {eps:.4f} (P{eps_percentile} of the "
              f"{min_samples}-NN distance)")
    labels = pd.Series(DBSCAN(eps=eps, min_samples=min_samples).fit_predict(Z), index=X.index)
    score = pd.Series(kdist, index=X.index)
    mask = labels == -1
    n_clusters = len(set(labels) - {-1})
    print(f"Clusters found: {n_clusters}")
    idx, records = report("DBSCAN", f"noise label = -1 (eps={eps:.4g}, min_samples={min_samples})",
                          mask, score, dropped)
    return {"outliers": idx, "labels": labels, "core_distance": score, "eps": eps,
            "min_samples": min_samples, "n_clusters": n_clusters, "records": records}
