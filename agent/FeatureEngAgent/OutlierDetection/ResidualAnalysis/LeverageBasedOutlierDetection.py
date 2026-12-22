"""
Leverage-based outlier detection (OLS only)

Hat matrix  H = X (XᵀX)⁻¹ Xᵀ ;  leverage h_ii = diag(H)
n = number of observations, p = number of estimated parameters incl. intercept
Σ h_ii = p, so the average leverage is p/n.

| Method                    | Flag      |
|---------------------------|-----------|
| Average Leverage          | h > p/n   |
| Leverage Threshold        | h > 2p/n  |
| High Leverage Threshold   | h > 3p/n  |

h_ii is computed from the formula and checked against
statsmodels OLSInfluence.hat_matrix_diag.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ols_base import fit_ols, print_flagged  # noqa: E402


def hat_matrix(X):
    """H = X (XᵀX)⁻¹ Xᵀ  (n × n). pinv is used for numerical stability."""
    X = np.asarray(X, dtype=float)
    return X @ np.linalg.pinv(X.T @ X) @ X.T


def LeverageBasedOutlierDetection(endog=None, exog=None, results=None, full_matrix_max_n=5000):
    """
    Parameters
    ----------
    endog : continuous target (categorical raises TypeError)
    exog : DataFrame of numeric predictors (constant added automatically)
    results : optional fitted statsmodels OLS results
    full_matrix_max_n : build the full n×n H only up to this n; above it only
        diag(H) is computed (same values, far less memory)

    Returns dict: leverage table, H (or None), flagged index lists
    """
    m = fit_ols(endog, exog, results)
    X, n, p, idx = m["X"].values, m["n"], m["p"], m["index"]

    if n <= full_matrix_max_n:
        H = hat_matrix(X)
        h = np.diag(H)
    else:
        H = None
        h = np.einsum("ij,jk,ik->i", X, np.linalg.pinv(X.T @ X), X)   # diag(H) only

    h_sm = np.asarray(m["influence"].hat_matrix_diag)
    agree = np.allclose(h, h_sm, atol=1e-8)

    print("\n=== Leverage-based Outlier Detection (OLS) ===")
    print(f"n = {n}, p = {p} (parameters incl. intercept)")
    print(f"H = X(XᵀX)⁻¹Xᵀ {'built (n×n)' if H is not None else 'diagonal only (large n)'}; "
          f"trace(H) = {h.sum():.4f} (should equal p = {p})")
    print(f"Matches statsmodels OLSInfluence.hat_matrix_diag: {agree}")

    t1, t2, t3 = p / n, 2 * p / n, 3 * p / n
    out = {
        "above_average": print_flagged("Average Leverage", f"h > p/n = {t1:.4f}", h, h > t1, idx),
        "leverage_2pn": print_flagged("Leverage Threshold", f"h > 2p/n = {t2:.4f}", h, h > t2, idx),
        "high_leverage_3pn": print_flagged("High Leverage Threshold", f"h > 3p/n = {t3:.4f}",
                                           h, h > t3, idx),
    }
    print("\nHigh leverage = unusual predictor values; it is influential only if the "
          "residual is also large (see Cook's distance / DFFITS).")

    out["table"] = pd.DataFrame({"leverage": h, ">p/n": h > t1, ">2p/n": h > t2,
                                 ">3p/n": h > t3}, index=idx)
    out["H"] = H
    out["thresholds"] = {"p/n": t1, "2p/n": t2, "3p/n": t3}
    return out
