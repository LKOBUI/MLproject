"""
Shared helpers for the univariate outlier methods in this folder.

- Only continuous numerical columns are checked: numeric (not boolean) with more than
  `min_unique` distinct values. Integer category codes are skipped (Outliear.txt, note 3).
- Every method returns a `records` table: row, column, value, score, method, threshold,
  decision (note 7). Nothing is deleted; flagged rows are only reported.
- Methods that learn values (mean, quartiles, ...) return them as `fitted`. Pass it back
  with `fitted=` to apply the training values to validation/test data (note 8).
"""
import numpy as np
import pandas as pd

RECORD_COLUMNS = ["row", "column", "value", "score", "method", "threshold", "decision"]


def select_continuous(df, columns=None, min_unique=10, fitted=None):
    """Return (X as float DataFrame, {skipped column: reason})."""
    df = pd.DataFrame(df)
    if fitted is not None:                       # test data: use the training columns as-is
        return df[fitted["columns"]].astype(float), {}
    cols = list(columns) if columns is not None else list(df.columns)
    keep, skipped = [], {}
    for c in cols:
        s = df[c]
        if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
            skipped[c] = f"not numeric ({s.dtype})"
        elif s.nunique(dropna=True) <= min_unique:
            skipped[c] = f"only {s.nunique(dropna=True)} unique values (category code)"
        else:
            keep.append(c)
    if skipped:
        print("Skipped columns: " + "; ".join(f"{c}: {r}" for c, r in skipped.items()))
    if not keep:
        raise ValueError("No continuous numerical columns to check.")
    return df[keep].astype(float), skipped


def report(method, rule, X, flags, scores=None, threshold=None):
    """Print the per-column result and build the outlier dict and records table."""
    flags = flags.fillna(False).astype(bool)
    print(f"\n=== {method} [{rule}] ===")
    out, rows = {}, []
    for c in flags.columns:
        idx = flags.index[flags[c]].tolist()
        out[c] = idx
        print(f"  {c}: {len(idx)} outlier(s)" + (f" -> rows {idx[:30]}" if idx else "")
              + (" ..." if len(idx) > 30 else ""))
        for i in idx:
            rows.append({"row": i, "column": c, "value": X.at[i, c],
                         "score": scores.at[i, c] if scores is not None else np.nan,
                         "method": method, "threshold": threshold or rule,
                         "decision": "flagged: investigate, not deleted"})
    print(f"Rows with an outlier in any column: {int(flags.any(axis=1).sum())} of {len(flags)}")
    return out, pd.DataFrame(rows, columns=RECORD_COLUMNS)
