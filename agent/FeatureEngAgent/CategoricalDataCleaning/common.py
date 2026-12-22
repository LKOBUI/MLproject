"""Shared helpers for categorical data cleaning."""

import pandas as pd


def categorical_columns(df, columns=None, max_unique_numeric=None):
    """
    Columns to clean: the given list, or every object / category / string column.
    max_unique_numeric: also include numeric columns with at most this many unique values.
    """
    if columns is not None:
        cols = [columns] if isinstance(columns, str) else list(columns)
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"Columns not found: {missing}")
        return cols
    cols = [c for c in df.columns
            if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c])
            or isinstance(df[c].dtype, pd.CategoricalDtype)]
    if max_unique_numeric:
        cols += [c for c in df.select_dtypes("number").columns
                 if df[c].nunique() <= max_unique_numeric]
    return cols


def as_object(s):
    """Category dtype -> object so new labels can be assigned."""
    return s.astype(object) if isinstance(s.dtype, pd.CategoricalDtype) else s.copy()


def print_mapping(col, mapping, before_counts, max_show=30):
    changed = {k: v for k, v in mapping.items() if k != v}
    if not changed:
        print(f"  {col}: no changes")
        return
    print(f"  {col}: {len(changed)} label(s) changed")
    for i, (k, v) in enumerate(sorted(changed.items(), key=lambda t: -before_counts.get(t[0], 0))):
        if i >= max_show:
            print(f"    ... and {len(changed) - max_show} more")
            break
        print(f"    {k!r:30} -> {v!r}  ({before_counts.get(k, 0)} rows)")
