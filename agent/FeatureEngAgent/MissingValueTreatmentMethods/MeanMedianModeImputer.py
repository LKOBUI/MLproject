"""
Mean, median and mode imputation that learns its fill values on one dataset
(train rows) and applies the same values to another (test rows), so test values
never leak into the fill values.

APIs
----
MeanMedianModeImputer(df, method, columns=None, exclude=None, fitted=None, verbose=True)
    fitted=None -> learn the fill values from df, then fill df        (train rows)
    fitted=dict -> fill df with the values learned earlier            (test rows)
    Returns (filled DataFrame, fitted dict)

Methods
-------
'mean'   numeric columns only; each NaN becomes the column mean
'median' numeric columns only; each NaN becomes the column median
'mode'   any column; each NaN becomes the most frequent value
         (on a tie, the smallest value, so the result is always the same)

Default columns (columns=None)
------------------------------
mean / median -> every numeric column
mode          -> every non-numeric column (text, category, boolean)
Pass columns explicitly for number-coded categories (e.g. origin = 1, 2, 3).

Example
-------
train_f, fitted = MeanMedianModeImputer(train, "median", exclude=["mpg"])
test_f, _       = MeanMedianModeImputer(test, "median", fitted=fitted)

The fitted dict holds plain Python values only, so it can be written to JSON:
{"method": "median", "columns": [...], "fill_values": {col: value}, "skipped": {col: reason}}
"""

import numpy as np
import pandas as pd

METHODS = ("mean", "median", "mode")


def _plain(value):
    """numpy scalar -> plain Python value, so the fitted dict is JSON-friendly."""
    return value.item() if isinstance(value, np.generic) else value


def _default_columns(df, method):
    numeric = df.select_dtypes("number").columns
    if method in ("mean", "median"):
        return list(numeric)
    return [c for c in df.columns if c not in set(numeric)]


def _fill_value(s, method):
    """Fill value learned from one column; None when the column has no values."""
    s = s.dropna()
    if s.empty:
        return None
    if method == "mean":
        return _plain(s.mean())
    if method == "median":
        return _plain(s.median())
    try:
        return _plain(s.mode().iloc[0])           # mode() is sorted: a tie gives the smallest
    except TypeError:                              # mixed types that cannot be sorted
        return _plain(s.value_counts().index[0])


def _fit(df, method, columns, exclude):
    cols = list(columns) if columns is not None else _default_columns(df, method)
    if exclude:
        cols = [c for c in cols if c not in set(exclude)]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Columns not found: {missing}")
    if method in ("mean", "median"):
        bad = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]
        if bad:
            raise ValueError(f"'{method}' needs numeric columns; not numeric: {bad}. "
                             "Use method='mode' for these.")

    fill_values, skipped = {}, {}
    for c in cols:
        value = _fill_value(df[c], method)
        if value is None:
            skipped[c] = "no observed values to learn from"
        else:
            fill_values[c] = value
    return {"method": method, "columns": cols, "fill_values": fill_values, "skipped": skipped}


def MeanMedianModeImputer(df, method="mean", columns=None, exclude=None, fitted=None,
                          verbose=True):
    """
    Parameters
    ----------
    df : DataFrame
        The rows to fill (train rows on the first call, test rows with fitted=).
    method : 'mean' | 'median' | 'mode'
        Ignored when fitted is given (the fitted method is used).
    columns : list or None
        Columns to impute. None -> the default columns of the method (see module help).
    exclude : list or None
        Columns never imputed, e.g. the target.
    fitted : dict or None
        The fitted dict returned by an earlier call on the train rows.
    verbose : bool
        Print a short report.

    Returns
    -------
    (DataFrame, dict)
        The filled copy of df, and the fitted dict (method, columns, fill_values, skipped).
        Every column is learned even if it has no NaN in df, so a column that is
        complete in train but has NaN in test still gets filled.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    if fitted is None:
        method = str(method).lower().strip()
        if method not in METHODS:
            raise ValueError(f"Unknown method '{method}'. Choose from {list(METHODS)}")
        fitted = _fit(df, method, columns, exclude)
        source = "learned from these rows"
    else:
        missing = [c for c in fitted["fill_values"] if c not in df.columns]
        if missing:
            raise ValueError(f"Columns of the fitted imputer not found: {missing}")
        source = "learned earlier (fitted=)"

    out = df.copy()
    filled = {}
    for c, value in fitted["fill_values"].items():
        n = int(out[c].isna().sum())
        if n:
            out[c] = out[c].fillna(value)
            filled[c] = n

    if verbose:
        print(f"\n=== {fitted['method'].capitalize()} imputation ({source}) ===")
        print(f"Columns: {fitted['columns']}")
        print(f"Cells filled: {sum(filled.values())} {filled if filled else ''}")
        if fitted["skipped"]:
            print(f"Skipped (no observed values): {list(fitted['skipped'])}")
        left = out[fitted["columns"]].isna().sum()
        left = left[left > 0]
        if not left.empty:
            print(f"Still missing: {left.to_dict()}")
    return out, fitted
