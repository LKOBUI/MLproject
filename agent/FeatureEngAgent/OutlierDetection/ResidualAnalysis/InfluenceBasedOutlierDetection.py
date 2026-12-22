"""
Influence-based outlier detection (OLS only) — statsmodels OLSInfluence

| Method            | Flag                                   | statsmodels attribute   |
|-------------------|----------------------------------------|-------------------------|
| Cook's Distance   | D_i > 4/n                              | cooks_distance[0]       |
| Cook's Distance   | D_i > 1                                | cooks_distance[0]       |
| DFFITS            | |DFFITS| > 2·sqrt(p/n)                 | dffits[0]               |
| DFBETAS           | |DFBETAS| > 2/sqrt(n)  (per parameter)  | dfbetas                 |
| COVRATIO          | |COVRATIO - 1| > 3p/n                  | cov_ratio               |

n = number of observations, p = number of estimated parameters incl. intercept
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ols_base import fit_ols, print_flagged  # noqa: E402


def InfluenceBasedOutlierDetection(endog=None, exog=None, results=None):
    """
    Parameters
    ----------
    endog : continuous target (categorical raises TypeError)
    exog : DataFrame of numeric predictors (constant added automatically)
    results : optional fitted statsmodels OLS results

    Returns dict: table, dfbetas DataFrame and flagged index lists
    """
    m = fit_ols(endog, exog, results)
    infl, n, p, idx = m["influence"], m["n"], m["p"], m["index"]
    names = list(m["X"].columns)

    cooks = np.asarray(infl.cooks_distance[0])
    dffits = np.asarray(infl.dffits[0])
    dfbetas = pd.DataFrame(np.asarray(infl.dfbetas), index=idx, columns=names)
    covratio = np.asarray(infl.cov_ratio)

    t_dffits = 2 * np.sqrt(p / n)
    t_dfbetas = 2 / np.sqrt(n)
    t_cov = 3 * p / n

    print("\n=== Influence-based Outlier Detection (OLS) ===")
    print(f"n = {n}, p = {p} (parameters incl. intercept)")
    out = {
        "cooks_gt_4n": print_flagged("Cook's Distance", f"D_i > 4/n = {4 / n:.4f}",
                                     cooks, cooks > 4 / n, idx),
        "cooks_gt_1": print_flagged("Cook's Distance", "D_i > 1", cooks, cooks > 1, idx),
        "dffits": print_flagged("DFFITS", f"|DFFITS| > 2·sqrt(p/n) = {t_dffits:.4f}",
                                dffits, np.abs(dffits) > t_dffits, idx),
    }

    print(f"\nDFBETAS  [|DFBETAS| > 2/sqrt(n) = {t_dfbetas:.4f}]  (per parameter)")
    dfb_flags = {}
    for c in names:
        mask = dfbetas[c].abs() > t_dfbetas
        dfb_flags[c] = dfbetas.index[mask].tolist()
        top = dfbetas.loc[mask, c].abs().sort_values(ascending=False).index[:50]
        shown = ", ".join(f"{i} ({dfbetas.loc[i, c]:.4g})" for i in top)
        print(f"  {c}: {int(mask.sum())} flagged" + (f" -> {shown}" if mask.any() else ""))
    any_dfb = (dfbetas.abs() > t_dfbetas).any(axis=1)
    print(f"  Rows flagged on any parameter: {int(any_dfb.sum())}")
    out["dfbetas"] = dfb_flags

    dev = covratio - 1
    out["covratio"] = print_flagged("COVRATIO", f"|COVRATIO - 1| > 3p/n = {t_cov:.4f}",
                                    covratio, np.abs(dev) > t_cov, idx)
    print("COVRATIO > 1 + 3p/n: point improves precision · < 1 - 3p/n: point degrades precision")

    flags = pd.DataFrame({
        "cooks_d": cooks, "D>4/n": cooks > 4 / n, "D>1": cooks > 1,
        "dffits": dffits, "|DFFITS|>thr": np.abs(dffits) > t_dffits,
        "any |DFBETAS|>thr": any_dfb.values,
        "covratio": covratio, "|COVRATIO-1|>3p/n": np.abs(dev) > t_cov,
    }, index=idx)
    flags["n_flags"] = flags[["D>4/n", "|DFFITS|>thr", "any |DFBETAS|>thr",
                              "|COVRATIO-1|>3p/n"]].sum(axis=1)
    multi = flags.index[flags["n_flags"] >= 3].tolist()
    print(f"\nRows flagged by 3+ of the 4 influence rules (strongest candidates): {multi or 'none'}")
    out["table"] = flags
    out["dfbetas_values"] = dfbetas
    out["thresholds"] = {"cooks_4n": 4 / n, "cooks_1": 1, "dffits": t_dffits,
                         "dfbetas": t_dfbetas, "covratio": t_cov}
    return out
