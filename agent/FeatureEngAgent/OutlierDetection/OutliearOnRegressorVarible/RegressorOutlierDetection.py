"""
Outlier detection on regressor (predictor) variables — input: a DataFrame only.
Only numeric columns are used.

| Method               | Technique                 | Python function                      | Flag (default)              |
|----------------------|---------------------------|--------------------------------------|-----------------------------|
| Z-Score              | Standard deviation        | scipy.stats.zscore                   | |z| > 3                     |
| Modified Z-Score     | Median Absolute Deviation | scipy.stats.median_abs_deviation     | |M| > 3.5                   |
| IQR                  | Quartile range            | pandas.quantile                      | < Q1-1.5·IQR or > Q3+1.5·IQR|
| Mahalanobis Distance | Multivariate distance     | scipy.spatial.distance.mahalanobis   | D² > χ²(p, 0.975)           |
| Isolation Forest     | Anomaly detection         | sklearn.ensemble.IsolationForest     | predict == -1               |
| Local Outlier Factor | Local density             | sklearn.neighbors.LocalOutlierFactor | fit_predict == -1           |

Z-Score, Modified Z-Score and IQR are univariate (per column).
Mahalanobis, Isolation Forest and LOF are multivariate (whole row).
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import mahalanobis
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler


def _numeric(df):
    X = pd.DataFrame(df).select_dtypes(include=["number", "bool"]).astype(float)
    if X.empty:
        raise ValueError("No numeric columns found.")
    return X


def _print_univariate(title, rule, flags):
    print(f"\n=== {title} [{rule}] ===")
    any_row = flags.any(axis=1)
    for c in flags.columns:
        idx = flags.index[flags[c]].tolist()
        print(f"  {c}: {len(idx)} outlier(s)" + (f" -> index {idx[:50]}" if idx else "")
              + (" ..." if len(idx) > 50 else ""))
    print(f"Rows with an outlier in any column: {int(any_row.sum())} of {len(flags)}")
    return {c: flags.index[flags[c]].tolist() for c in flags.columns}


def _print_multivariate(title, rule, mask, score, n_used, dropped):
    print(f"\n=== {title} [{rule}] ===")
    if dropped:
        print(f"Rows with missing values skipped: {dropped}")
    idx = mask.index[mask].tolist()
    print(f"Outliers: {len(idx)} of {n_used} ({100 * len(idx) / max(n_used, 1):.2f}%)")
    if idx:
        top = score[mask].sort_values(ascending=False).index[:50]
        print("Index (score): " + ", ".join(f"{i} ({score[i]:.4g})" for i in top))
    return idx


# ---------------------------------------------------------------------- #
def ZScore(df, threshold=3.0):
    """z = (x - mean) / std  (scipy.stats.zscore, NaNs ignored). Assumes roughly normal data."""
    X = _numeric(df)
    z = X.apply(lambda s: pd.Series(stats.zscore(s, nan_policy="omit"), index=s.index))
    flags = z.abs() > threshold
    out = _print_univariate("Z-Score", f"|z| > {threshold}", flags)
    return {"outliers": out, "scores": z}


def ModifiedZScore(df, threshold=3.5):
    """M = 0.6745 (x - median) / MAD  (Iglewicz & Hoaglin). Robust to outliers and skew."""
    X = _numeric(df)
    med = X.median()
    mad = X.apply(lambda s: stats.median_abs_deviation(s, nan_policy="omit"))
    zero = mad[mad == 0].index.tolist()
    if zero:
        print(f"MAD = 0 for {zero}: modified z-score undefined, columns skipped.")
    M = 0.6745 * (X - med) / mad.replace(0, np.nan)
    flags = M.abs() > threshold
    out = _print_univariate("Modified Z-Score (MAD)", f"|M| > {threshold}", flags)
    return {"outliers": out, "scores": M}


def IQR(df, k=1.5):
    """Outside [Q1 - k·IQR, Q3 + k·IQR] (pandas.quantile). k = 3 for 'extreme' outliers."""
    X = _numeric(df)
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - k * iqr, q3 + k * iqr
    flags = (X < lower) | (X > upper)
    bounds = pd.DataFrame({"Q1": q1, "Q3": q3, "IQR": iqr, "lower": lower, "upper": upper})
    print("\nIQR bounds:")
    print(bounds.round(4).to_string())
    out = _print_univariate("IQR", f"outside Q1-{k}·IQR .. Q3+{k}·IQR", flags)
    return {"outliers": out, "bounds": bounds}


def MahalanobisDistance(df, alpha=0.025):
    """
    D = sqrt((x-μ)ᵀ S⁻¹ (x-μ))  per row (scipy.spatial.distance.mahalanobis).
    Flag D² > χ²(p, 1-alpha). Assumes roughly multivariate normal data; the
    mean/covariance are themselves affected by outliers (masking).
    """
    X = _numeric(df)
    Xc = X.dropna()
    VI = np.linalg.pinv(np.cov(Xc.values, rowvar=False))
    mu = Xc.mean().values
    d = pd.Series([mahalanobis(row, mu, VI) for row in Xc.values], index=Xc.index)
    cutoff = stats.chi2.ppf(1 - alpha, df=X.shape[1])
    mask = d ** 2 > cutoff
    idx = _print_multivariate("Mahalanobis Distance",
                              f"D² > χ²({X.shape[1]}, {1 - alpha}) = {cutoff:.3f}",
                              mask, d ** 2, len(Xc), len(X) - len(Xc))
    return {"outliers": idx, "distance": d, "cutoff_D2": cutoff}


def IsolationForestDetection(df, contamination="auto", n_estimators=200, random_state=0):
    """sklearn IsolationForest; outliers are isolated in fewer random splits."""
    X = _numeric(df)
    Xc = X.dropna()
    model = IsolationForest(n_estimators=n_estimators, contamination=contamination,
                            random_state=random_state)
    pred = model.fit_predict(Xc.values)
    score = pd.Series(-model.score_samples(Xc.values), index=Xc.index)   # higher = more anomalous
    mask = pd.Series(pred == -1, index=Xc.index)
    idx = _print_multivariate("Isolation Forest", f"predict == -1 (contamination={contamination})",
                              mask, score, len(Xc), len(X) - len(Xc))
    return {"outliers": idx, "anomaly_score": score}


def LocalOutlierFactorDetection(df, n_neighbors=20, contamination="auto"):
    """sklearn LocalOutlierFactor on standardized data; low local density vs neighbours."""
    X = _numeric(df)
    Xc = X.dropna()
    Z = StandardScaler().fit_transform(Xc.values)
    model = LocalOutlierFactor(n_neighbors=min(n_neighbors, len(Xc) - 1),
                               contamination=contamination)
    pred = model.fit_predict(Z)
    score = pd.Series(-model.negative_outlier_factor_, index=Xc.index)   # LOF, >1 = outlier-ish
    mask = pd.Series(pred == -1, index=Xc.index)
    idx = _print_multivariate("Local Outlier Factor",
                              f"fit_predict == -1 (n_neighbors={n_neighbors}, "
                              f"contamination={contamination})",
                              mask, score, len(Xc), len(X) - len(Xc))
    return {"outliers": idx, "lof": score}


def RegressorOutlierDetection(df):
    """Run all six methods and print a per-row summary of how many methods flag it."""
    X = _numeric(df)
    res = {
        "ZScore": ZScore(X),
        "ModifiedZScore": ModifiedZScore(X),
        "IQR": IQR(X),
        "Mahalanobis": MahalanobisDistance(X),
        "IsolationForest": IsolationForestDetection(X),
        "LOF": LocalOutlierFactorDetection(X),
    }
    summary = pd.DataFrame(False, index=X.index, columns=list(res))
    for k in ("ZScore", "ModifiedZScore", "IQR"):
        for idx in res[k]["outliers"].values():
            summary.loc[idx, k] = True
    for k in ("Mahalanobis", "IsolationForest", "LOF"):
        summary.loc[res[k]["outliers"], k] = True
    summary["n_methods"] = summary.sum(axis=1)
    top = summary[summary["n_methods"] > 0].sort_values("n_methods", ascending=False)
    print("\n=== Summary: rows flagged by at least one method ===")
    print(top.head(30).to_string() if not top.empty else "No outliers flagged.")
    res["summary"] = summary
    return res
