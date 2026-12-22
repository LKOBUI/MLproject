"""
A2. Rank-based correlation: Spearman's ρ (SciPy)

Spearman ρ = Pearson correlation of the ranks. Measures monotonic association;
robust to outliers and non-normal data. H0: ρ = 0.
"""

import numpy as np
import pandas as pd
from scipy import stats


def _strength(r):
    a = abs(r)
    if a < 0.1:
        return "Negligible"
    if a < 0.3:
        return "Weak"
    if a < 0.5:
        return "Moderate"
    if a < 0.7:
        return "Strong"
    return "Very strong"


def Spearman(endog, exog, alpha=0.05):
    """
    Spearman correlation of endog with every numeric feature in exog
    (scipy.stats.spearmanr).

    Returns DataFrame: Feature, n, rho, p-value, Strength, Pearson r, |rho|-|r|, Conclusion
    A clearly larger |rho| than |Pearson r| suggests a monotonic but non-linear
    relationship (or outliers affecting Pearson).
    """
    X = pd.DataFrame(exog).select_dtypes(include=["number", "bool"]).astype(float)
    y = pd.Series(np.asarray(endog, dtype=float).ravel(), index=X.index, name="y")

    rows = []
    for col in X.columns:
        d = pd.concat([y, X[col]], axis=1).dropna()
        a, b = d.iloc[:, 0], d.iloc[:, 1]
        if len(d) < 3 or a.nunique() < 2 or b.nunique() < 2:
            rows.append({"Feature": col, "Conclusion": "skipped (constant or n<3)"})
            continue
        rho, p = stats.spearmanr(a, b)
        r = stats.pearsonr(a, b).statistic
        direction = "positive" if rho > 0 else "negative"
        if p < alpha:
            concl = f"Significant {_strength(rho).lower()} {direction} monotonic association"
            if abs(rho) - abs(r) > 0.1:
                concl += " (likely non-linear / outlier-affected: |ρ| > |r|)"
        else:
            concl = "No significant monotonic association"
        rows.append({"Feature": col, "n": len(d), "rho": rho, "p-value": p,
                     "Strength": _strength(rho), "Pearson r": r,
                     "|rho|-|r|": abs(rho) - abs(r), "Conclusion": concl})
    res = pd.DataFrame(rows)
    print(f"\n=== Spearman rank correlation with endog (alpha={alpha}) ===")
    print(res.round(4).to_string(index=False))
    return res
