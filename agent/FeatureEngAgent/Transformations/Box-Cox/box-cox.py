"""
Box-Cox transformation with scipy.stats.boxcox() (method B of "Feature transformation Rule.txt").

scipy.stats.boxcox(x) with no lmbda estimates the optimal lambda automatically (maximum
likelihood) and returns (transformed x, lambda). The grid search alternative (method L) is
boxcox_llf.py; B and L are alternative methods, never both in one configuration.

Rules (Feature transformation Rule.txt, section 3.1 and section 4):
    - box-cox API scipy boxcox(); find the optimal lambda automatically
    - all variables must be continuous and numerical, and strictly positive
      (Box-Cox does not accept zero or negative values; nothing is shifted silently)
    - lambda is chosen independently for each variable; all transformed columns together
      form ONE dataset
    - estimate lambda on training data only, then apply the same lambda to test data

APIs
    check_strictly_positive(df, variables)       -> {var: {"n", "n_missing", "min", "strictly_positive"}}
    BoxCoxAutoLambda(df, variables)              -> {var: {"lambda", "llf_at_lambda", "n_fit"}}   (fit, train rows)
    ApplyBoxCoxLambda(df, params, suffix=None)   -> DataFrame with the lambdas applied             (train or test rows)
    InverseBoxCox(values, lmbda)                 -> values on the original scale

Box-Cox:  y(λ) = (x^λ - 1) / λ   if λ ≠ 0
          y(λ) = ln(x)           if λ = 0      (x must be > 0)
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import inv_boxcox

METHOD = "boxcox"
API = "scipy.stats.boxcox"


def _values(s):
    """Finite float values of a column; NaN (missing) is left out."""
    x = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
    return x[np.isfinite(x)]


def check_strictly_positive(df, variables):
    """Box-Cox needs x > 0. Returns per variable: rows, missing rows, minimum, strictly_positive."""
    out = {}
    for v in variables:
        s = pd.to_numeric(df[v], errors="coerce")
        x = _values(s)
        mn = float(x.min()) if len(x) else None
        out[v] = {"n": int(len(s)), "n_missing": int(s.isna().sum()), "min": mn,
                  "strictly_positive": bool(mn is not None and mn > 0)}
    return out


def BoxCoxAutoLambda(df, variables):
    """
    For each variable independently: scipy.stats.boxcox(x) -> optimal lambda (MLE).
    Pass the TRAIN rows only. Missing values are left out of the fit.
    Returns {var: {"lambda", "llf_at_lambda", "n_fit"}}; raises ValueError for x <= 0.
    """
    params = {}
    for v in variables:
        x = _values(df[v])
        if len(x) < 2:
            raise ValueError(f"'{v}': fewer than 2 values, lambda cannot be estimated")
        if np.any(x <= 0):
            raise ValueError(f"'{v}' has values <= 0: Box-Cox needs strictly positive values")
        if np.ptp(x) == 0:
            raise ValueError(f"'{v}' is constant: lambda cannot be estimated")
        _, lmb = stats.boxcox(x)
        params[v] = {"lambda": float(lmb), "llf_at_lambda": float(stats.boxcox_llf(lmb, x)),
                     "n_fit": int(len(x))}
    return params


def ApplyBoxCoxLambda(df, params, suffix=None):
    """
    Apply each variable's fitted lambda (from BoxCoxAutoLambda or the LLF grid search) to df,
    which may be train or test rows. Missing values stay missing.
    suffix=None replaces the column; suffix="_boxcox" adds a new column and keeps the original.
    """
    out = df.copy()
    for v, p in params.items():
        lmb = p["lambda"] if isinstance(p, dict) else float(p)
        s = pd.to_numeric(out[v], errors="coerce").astype(float)
        ok = s.notna()
        if (s[ok] <= 0).any():
            raise ValueError(f"'{v}' has values <= 0 in these rows: Box-Cox cannot be applied")
        t = s.copy()
        t[ok] = stats.boxcox(s[ok].to_numpy(), lmbda=lmb)
        out[v if suffix is None else v + suffix] = t
    return out


def InverseBoxCox(values, lmbda):
    """Back to the original scale: x = inv_boxcox(y, λ). Used for target predictions."""
    y = np.asarray(values, dtype=float)
    x = inv_boxcox(y, lmbda)
    return pd.Series(x, index=values.index) if isinstance(values, pd.Series) else x
