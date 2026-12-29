"""
Shared helpers for the multivariate outlier methods (Numerical-basedmethods, Mixed-typemethods).

- Numerical methods use continuous numerical columns only (numeric, not boolean, more than
  `min_unique` distinct values). Integer category codes are treated as categorical (note 3).
- Rows with missing values are skipped and reported.
- Scale-sensitive methods standardize the columns first (note 2).
- Every method returns `records` (row, score, method, threshold, decision; note 7) and, where
  the method can score new rows, a `model` dict: pass it back with `model=` to apply the
  training fit to validation/test data (note 8).
- Distance/error scores (always positive and right-skewed) use threshold="chi2" by default:
  the scores are matched to a scaled chi-square distribution g·χ²(h) with the same mean and
  variance (Box, 1954): g = var / (2·mean), h = 2·mean² / var; flag scores above
  g·χ²_{1-0.01}(h). Other options: "robust" = median + 3·MAD_n (flags more rows on skewed
  scores), or a number = that percentile of the training scores.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler

RECORD_COLUMNS = ["row", "score", "method", "threshold", "decision"]


def _is_continuous(s, min_unique):
    return (pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
            and s.nunique(dropna=True) > min_unique)


def select_numeric(df, columns=None, min_unique=10, model=None):
    """Return (X without missing rows, number of rows dropped). Uses model columns if given."""
    df = pd.DataFrame(df)
    if model is not None:
        cols = model["columns"]
    else:
        cand = list(columns) if columns is not None else list(df.columns)
        cols = [c for c in cand if _is_continuous(df[c], min_unique)]
        skipped = [c for c in cand if c not in cols]
        if skipped:
            print(f"Skipped (not continuous numerical): {skipped}")
        if len(cols) < 2:
            raise ValueError(f"Multivariate detection needs at least 2 continuous columns, got {cols}.")
    X = df[cols].astype(float)
    Xc = X.dropna()
    return Xc, len(X) - len(Xc)


def select_mixed(df, columns=None, min_unique=10):
    """Split columns into continuous numerical and categorical; drop rows with missing values."""
    df = pd.DataFrame(df)
    cand = list(columns) if columns is not None else list(df.columns)
    num = [c for c in cand if _is_continuous(df[c], min_unique)]
    cat = [c for c in cand if c not in num]
    data = df[cand].dropna()
    return data, num, cat, len(df) - len(data)


def fit_scaler(X, scale=True):
    return StandardScaler().fit(X.values) if scale else None


def transform(X, scaler):
    return scaler.transform(X.values) if scaler is not None else X.values


def score_threshold(scores, rule="chi2", alpha=0.01):
    """'chi2' -> moment-matched chi-square cut-off; 'robust' -> median + 3·MAD_n; number -> percentile."""
    s = np.asarray(scores, dtype=float)
    if rule == "chi2":
        m, v = s.mean(), s.var(ddof=1)
        if not (m > 0 and v > 0):
            return float(s.max())
        g, h = v / (2 * m), 2 * m * m / v
        return float(g * stats.chi2.ppf(1 - alpha, h))
    if rule == "robust":
        return float(np.median(s) + 3 * stats.median_abs_deviation(s, scale="normal"))
    return float(np.percentile(s, rule))


def report(method, rule, mask, score, n_dropped=0):
    """Print the result and return (outlier rows, records table)."""
    print(f"\n=== {method} [{rule}] ===")
    if n_dropped:
        print(f"Rows with missing values skipped: {n_dropped}")
    idx = mask.index[mask].tolist()
    print(f"Outliers: {len(idx)} of {len(mask)} ({100 * len(idx) / max(len(mask), 1):.2f}%)")
    if idx:
        top = score[mask].sort_values(ascending=False).index[:30]
        print("Row (score): " + ", ".join(f"{i} ({score[i]:.4g})" for i in top))
    records = pd.DataFrame({"row": idx, "score": score[mask].values, "method": method,
                            "threshold": rule, "decision": "flagged: investigate, not deleted"},
                           columns=RECORD_COLUMNS)
    return idx, records
