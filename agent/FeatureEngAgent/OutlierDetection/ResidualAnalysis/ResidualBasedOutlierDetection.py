"""
Residual-based outlier detection (OLS only) — statsmodels OLSInfluence

| Method                  | Common investigation threshold |
|-------------------------|--------------------------------|
| Standardized residuals  | |r_i| > 2                      |
| Standardized residuals  | |r_i| > 3                      |
| Studentized residuals   | |t_i| > 3                      |

Standardized (internally studentized) r_i = OLSInfluence.resid_studentized_internal
Studentized  (externally studentized) t_i = OLSInfluence.resid_studentized_external
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ols_base import fit_ols, print_flagged  # noqa: E402


def ResidualBasedOutlierDetection(endog=None, exog=None, results=None):
    """
    Parameters
    ----------
    endog : continuous target (categorical raises TypeError)
    exog : DataFrame of numeric predictors (constant added automatically)
    results : optional fitted statsmodels OLS results (instead of endog/exog)

    Returns dict: table (DataFrame of residual measures + flags) and flagged index lists
    """
    m = fit_ols(endog, exog, results)
    infl, idx = m["influence"], m["index"]
    r = np.asarray(infl.resid_studentized_internal)
    t = np.asarray(infl.resid_studentized_external)

    print("\n=== Residual-based Outlier Detection (OLS) ===")
    print(f"n = {m['n']}, p = {m['p']} (parameters incl. intercept)")
    out = {
        "std_resid_gt2": print_flagged("Standardized residuals", "|r_i| > 2", r, np.abs(r) > 2, idx),
        "std_resid_gt3": print_flagged("Standardized residuals", "|r_i| > 3", r, np.abs(r) > 3, idx),
        "stud_resid_gt3": print_flagged("Studentized residuals", "|t_i| > 3", t, np.abs(t) > 3, idx),
    }
    print("\n|r| > 2: investigate (≈5% expected by chance) · |r| > 3 and |t| > 3: likely outliers")

    out["table"] = pd.DataFrame({
        "residual": np.asarray(m["results"].resid),
        "standardized_resid": r,
        "studentized_resid": t,
        "|r|>2": np.abs(r) > 2,
        "|r|>3": np.abs(r) > 3,
        "|t|>3": np.abs(t) > 3,
    }, index=idx)
    return out
