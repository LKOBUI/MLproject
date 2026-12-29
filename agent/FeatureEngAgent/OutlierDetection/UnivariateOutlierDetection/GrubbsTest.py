"""
Grubbs' Test (Outliear.txt, univariate method 7) — scipy.stats (t distribution), custom test.

Two-sided test for ONE outlier in approximately normal data:
    G = max|x_i - mean| / s
    G_crit = (n-1)/sqrt(n) · sqrt(t² / (n - 2 + t²)),  t = t_{1 - alpha/(2n), n-2}
G > G_crit -> the most extreme value is an outlier. With iterative=True the flagged value is
removed and the test repeated (at most `max_outliers` times); for several outliers the
Generalized ESD test (GeneralizedESDTest.py) is the better choice because it avoids masking.
Needs n >= 3; not meaningful for clearly non-normal data.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _univariate_common import report, select_continuous  # noqa: E402


def grubbs_critical(n, alpha=0.05):
    t = stats.t.ppf(1 - alpha / (2 * n), n - 2)
    return (n - 1) / np.sqrt(n) * np.sqrt(t ** 2 / (n - 2 + t ** 2))


def GrubbsTest(df, columns=None, alpha=0.05, iterative=True, max_outliers=10, min_unique=10):
    """Returns dict: outliers, scores (G for flagged rows), tests (one row per test step), records."""
    X, _ = select_continuous(df, columns, min_unique)
    flags = pd.DataFrame(False, index=X.index, columns=X.columns)
    scores = pd.DataFrame(np.nan, index=X.index, columns=X.columns)
    steps = []
    for c in X.columns:
        s = X[c].dropna()
        for step in range(1, max_outliers + 1):
            n = len(s)
            sd = s.std(ddof=1)
            if n < 3 or sd == 0:
                break
            idx = (s - s.mean()).abs().idxmax()
            G = abs(s[idx] - s.mean()) / sd
            crit = grubbs_critical(n, alpha)
            steps.append({"column": c, "step": step, "n": n, "row": idx, "value": s[idx],
                          "G": G, "G_critical": crit, "outlier": bool(G > crit)})
            if G <= crit:
                break
            flags.at[idx, c], scores.at[idx, c] = True, G
            s = s.drop(idx)
            if not iterative:
                break
    tests = pd.DataFrame(steps)
    print("\nGrubbs test steps:")
    print(tests.round(4).to_string(index=False) if not tests.empty else "  none")
    out, records = report("Grubbs' Test", f"G > G_crit (alpha={alpha}, two-sided)", X, flags, scores)
    return {"outliers": out, "scores": scores, "tests": tests, "records": records}
