"""
C2. Variance Inflation Factor (VIF), Tolerance and Generalized VIF (GVIF)

VIF_j       = 1 / (1 - R²_j)      (R²_j from regressing X_j on the other predictors)
Tolerance_j = 1 / VIF_j

GVIF (Fox & Monette, 1992) for a group of columns j (e.g. one-hot dummies of a
categorical, or polynomial terms):
    GVIF_j = det(R_jj) * det(R_-j-j) / det(R)
where R is the correlation matrix of all predictors. Compare
GVIF^(1/(2*df)) against sqrt(5) ≈ 2.24 or sqrt(10) ≈ 3.16 (the VIF scale).
For a single column GVIF == VIF.
"""

import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant


def _interpret(v):
    if v <= 1.0 + 1e-9:
        return "No collinearity"
    if v <= 5:
        return "Moderate"
    if v <= 10:
        return "High (needs attention)"
    return "Severe"


def vif_factor(endog, exog, groups=None):
    """
    Parameters
    ----------
    endog : array-like
        Target. Only used to align/drop rows with missing values
        (VIF depends on the predictors only).
    exog : DataFrame
        Predictors (numeric; one-hot encode categoricals beforehand).
        Do not include a constant; it is added for you.
    groups : dict or None
        For GVIF: {"group_name": [col1, col2, ...]}. Columns not in any group
        are treated as their own 1-column group. None -> every column alone.

    Returns
    -------
    vif_df : DataFrame   VIF, Tolerance, Interpretation per column
    gvif_df : DataFrame  GVIF, df, GVIF^(1/(2df)), Interpretation per group
    """
    X = pd.DataFrame(exog).select_dtypes("number")
    y = pd.Series(np.asarray(endog).ravel(), index=X.index, name="y")
    X = X.loc[pd.concat([y, X], axis=1).dropna().index]

    # ---------------- VIF (statsmodels) ----------------
    Xc = add_constant(X, has_constant="add")
    vifs = [variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])]
    vif_df = pd.DataFrame({"Feature": X.columns, "VIF": vifs})
    vif_df["Tolerance"] = 1 / vif_df["VIF"]
    vif_df["Interpretation"] = vif_df["VIF"].apply(_interpret)
    vif_df = vif_df.sort_values("VIF", ascending=False).reset_index(drop=True)

    print("\n=== Variance Inflation Factor ===")
    print(vif_df.round(4).to_string(index=False))
    print("\n| VIF | Interpretation |\n|---|---|\n| 1 | No collinearity |\n"
          "| 1–5 | Moderate |\n| 5–10 | High (needs attention) |\n| > 10 | Severe |")
    print("Tolerance < 0.1 (strict: < 0.2) signals a problem.")

    # ---------------- GVIF ----------------
    groups = dict(groups or {})
    grouped = {c for cols in groups.values() for c in cols}
    for c in X.columns:
        if c not in grouped:
            groups[c] = [c]

    R = np.corrcoef(X.values, rowvar=False)
    det_R = np.linalg.det(R)
    cols = list(X.columns)
    rows = []
    for name, gcols in groups.items():
        idx = [cols.index(c) for c in gcols]
        rest = [i for i in range(len(cols)) if i not in idx]
        det_g = np.linalg.det(R[np.ix_(idx, idx)])
        det_rest = np.linalg.det(R[np.ix_(rest, rest)]) if rest else 1.0
        gvif = det_g * det_rest / det_R if det_R > 0 else np.inf
        df = len(idx)
        adj = gvif ** (1 / (2 * df))
        rows.append({"Group": name, "df": df, "GVIF": gvif, "GVIF^(1/(2df))": adj,
                     # adj² is on the VIF scale -> same interpretation table
                     "Interpretation": _interpret(adj ** 2)})
    gvif_df = pd.DataFrame(rows).sort_values("GVIF^(1/(2df))", ascending=False)\
                                .reset_index(drop=True)

    print("\n=== Generalized VIF (GVIF) ===")
    print(gvif_df.round(4).to_string(index=False))
    print("Rule: GVIF^(1/(2df)) > sqrt(5)≈2.24 high, > sqrt(10)≈3.16 severe.")
    return vif_df, gvif_df
