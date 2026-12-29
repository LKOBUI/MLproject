"""
Generalized ESD Test (Outliear.txt, univariate method 8) — custom implementation (Rosner, 1983).

Tests for up to r outliers in approximately normal data. For i = 1 .. r:
    R_i   = max|x - mean| / s on the remaining values, then remove that value
    λ_i   = (n-i) · t_{p, n-i-1} / sqrt((n-i-1 + t²)(n-i+1)),  p = 1 - alpha / (2(n-i+1))
Number of outliers = the largest i with R_i > λ_i (all values removed up to that step).
Default r = 10% of the column's non-missing values (at least 1).
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _univariate_common import report, select_continuous  # noqa: E402


def gesd(s, max_outliers, alpha=0.05):
    """Return (outlier rows, table of R_i and λ_i) for one Series without NaN."""
    x, n, rows = s.copy(), len(s), []
    for i in range(1, max_outliers + 1):
        sd = x.std(ddof=1)
        if len(x) < 3 or sd == 0 or n - i - 1 < 1:
            break
        j = (x - x.mean()).abs().idxmax()
        R = abs(x[j] - x.mean()) / sd
        p = 1 - alpha / (2 * (n - i + 1))
        t = stats.t.ppf(p, n - i - 1)
        lam = (n - i) * t / np.sqrt((n - i - 1 + t ** 2) * (n - i + 1))
        rows.append({"i": i, "row": j, "value": x[j], "R": R, "lambda": lam})
        x = x.drop(j)
    table = pd.DataFrame(rows)
    k = max([r["i"] for r in rows if r["R"] > r["lambda"]], default=0)
    if not table.empty:
        table["outlier"] = table["i"] <= k
    return table["row"].tolist()[:k] if k else [], table


def GeneralizedESDTest(df, columns=None, alpha=0.05, max_outliers=None, min_unique=10):
    """Returns dict: outliers, scores (R_i for flagged rows), tests {column: table}, records."""
    X, _ = select_continuous(df, columns, min_unique)
    flags = pd.DataFrame(False, index=X.index, columns=X.columns)
    scores = pd.DataFrame(np.nan, index=X.index, columns=X.columns)
    tests = {}
    for c in X.columns:
        s = X[c].dropna()
        r = max_outliers or max(1, int(0.1 * len(s)))
        rows, table = gesd(s, r, alpha)
        tests[c] = table
        for j in rows:
            flags.at[j, c] = True
            scores.at[j, c] = table.loc[table["row"] == j, "R"].iloc[0]
        print(f"\n{c}: tested up to {r} outlier(s), found {len(rows)}")
    out, records = report("Generalized ESD Test", f"R_i > lambda_i (alpha={alpha})", X, flags, scores)
    return {"outliers": out, "scores": scores, "tests": tests, "records": records}
