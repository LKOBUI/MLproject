"""
A1. Linear correlation: Pearson and Point-biserial (SciPy)

Pearson r       : linear association between two continuous variables.
                  r = cov(X, Y) / (σX · σY), H0: ρ = 0 (t-test, df = n-2)
Point-biserial r: Pearson with one dichotomous (0/1) variable.
                  Equivalent to a two-sample t-test of the continuous variable
                  between the two groups.

Pearson(endog, exog) checks every pair (endog, feature): if either side is
binary it runs Point-biserial, otherwise Pearson.
"""

import numpy as np
import pandas as pd
from scipy import stats


def _prep(endog, exog):
    X = pd.DataFrame(exog)
    X = X.select_dtypes(include=["number", "bool"]).astype(float)
    y = pd.Series(np.asarray(endog, dtype=float).ravel(), index=X.index, name="y")
    return y, X


def _is_binary(s):
    return pd.Series(s).dropna().nunique() == 2


def _to01(s):
    """Map a 2-valued series to 0/1 (smaller value -> 0)."""
    s = pd.Series(s)
    lo = s.dropna().min()
    return (s != lo).astype(float).where(s.notna())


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


def _conclusion(r, p, alpha, kind):
    direction = "positive" if r > 0 else "negative"
    if p < alpha:
        return f"Significant {_strength(r).lower()} {direction} {kind} association"
    return f"No significant {kind} association"


def PointBiserial(endog, exog, alpha=0.05):
    """
    Point-biserial correlation between endog and every feature, for pairs
    where one side is binary (0/1). Pairs with no binary side are skipped.

    Returns DataFrame: Feature, Binary side, r_pb, p-value, Strength, Conclusion
    """
    y, X = _prep(endog, exog)
    rows = []
    for col in X.columns:
        d = pd.concat([y, X[col]], axis=1).dropna()
        a, b = d.iloc[:, 0], d.iloc[:, 1]
        if _is_binary(b):
            binary, cont, side = _to01(b), a, col
        elif _is_binary(a):
            binary, cont, side = _to01(a), b, "endog"
        else:
            continue
        r, p = stats.pointbiserialr(binary, cont)
        rows.append({"Feature": col, "Binary side": side, "n": len(d),
                     "r_pb": r, "p-value": p, "Strength": _strength(r),
                     "Conclusion": _conclusion(r, p, alpha, "point-biserial")})
    res = pd.DataFrame(rows, columns=["Feature", "Binary side", "n", "r_pb", "p-value",
                                      "Strength", "Conclusion"])
    print("\n=== Point-biserial correlation (scipy.stats.pointbiserialr) ===")
    print(res.round(4).to_string(index=False) if not res.empty
          else "No binary variable found — point-biserial not applicable.")
    return res


def Pearson(endog, exog, alpha=0.05):
    """
    Correlation of endog with every feature in exog.
    - If endog or the feature is binary -> Point-biserial (scipy.stats.pointbiserialr)
    - Otherwise                          -> Pearson (scipy.stats.pearsonr) with 95% CI

    Returns DataFrame: Feature, Test, r, CI, p-value, Strength, Conclusion
    """
    y, X = _prep(endog, exog)
    rows = []
    for col in X.columns:
        d = pd.concat([y, X[col]], axis=1).dropna()
        a, b = d.iloc[:, 0], d.iloc[:, 1]
        if len(d) < 3 or a.nunique() < 2 or b.nunique() < 2:
            rows.append({"Feature": col, "Test": "skipped (constant or n<3)"})
            continue
        if _is_binary(a) or _is_binary(b):
            binary, cont = (_to01(b), a) if _is_binary(b) else (_to01(a), b)
            r, p = stats.pointbiserialr(binary, cont)
            test, lo, hi = "Point-biserial", np.nan, np.nan
        else:
            res = stats.pearsonr(a, b)
            r, p = res.statistic, res.pvalue
            ci = res.confidence_interval(0.95)
            test, lo, hi = "Pearson", ci.low, ci.high
        rows.append({"Feature": col, "Test": test, "n": len(d), "r": r,
                     "CI 95% low": lo, "CI 95% high": hi, "p-value": p,
                     "Strength": _strength(r),
                     "Conclusion": _conclusion(r, p, alpha,
                                               "linear" if test == "Pearson" else "point-biserial")})
    res = pd.DataFrame(rows)
    print(f"\n=== Pearson / Point-biserial correlation with endog (alpha={alpha}) ===")
    print(res.round(4).to_string(index=False))
    print("Strength: <0.1 negligible · 0.1–0.3 weak · 0.3–0.5 moderate · 0.5–0.7 strong · ≥0.7 very strong")
    print("Pearson assumes linearity, roughly normal data and no strong outliers.")
    return res
