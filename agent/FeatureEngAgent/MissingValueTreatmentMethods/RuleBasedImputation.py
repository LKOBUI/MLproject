"""
Rule-based missing value treatment

APIs
----
RuleBasedImputation(exog, method)            mean | median | mode | deletion | all
MissingValueRemoval(endog, exog, method)     listwise | variable | both
ConstantImputation()                         TODO

Every treatment writes a separate copy of the dataset named
<dataset name>_<method>.<original extension> (original format kept).
"""

import pandas as pd

from dataset_io import load_dataset, save_dataset

IMPUTATION_METHODS = {
    "mean": "MeanImputation",
    "median": "MedianImputation",
    "mode": "ModeImputation",
    "deletion": "ListwiseDeletion",
}
REMOVAL_METHODS = {
    "listwise": "ListwiseDeletion",
    "variable": "VariableDeletion",
}


def _report(before, after, method):
    print(f"\n--- {method} ---")
    print(f"Missing cells: {int(before.isna().sum().sum())} -> {int(after.isna().sum().sum())}"
          f" | shape: {before.shape} -> {after.shape}")
    left = after.isna().sum()
    left = left[left > 0]
    if not left.empty:
        print("Columns still with missing values (not applicable to this method):")
        print(left.to_string())


# ---------------------------------------------------------------------- #
# 1. Rule-based imputation
# ---------------------------------------------------------------------- #
def _mean(df):
    out = df.copy()
    num = out.select_dtypes("number").columns
    out[num] = out[num].fillna(out[num].mean())
    return out


def _median(df):
    out = df.copy()
    num = out.select_dtypes("number").columns
    out[num] = out[num].fillna(out[num].median())
    return out


def _mode(df):
    out = df.copy()
    for c in out.columns:
        m = out[c].mode(dropna=True)
        if not m.empty:
            out[c] = out[c].fillna(m.iloc[0])
    return out


def _listwise(df):
    return df.dropna(axis=0, how="any").reset_index(drop=True)


_FUNCS = {"mean": _mean, "median": _median, "mode": _mode, "deletion": _listwise}


def RuleBasedImputation(exog, method="all", dataset_name=None, fmt="csv", out_dir=None):
    """
    Parameters
    ----------
    exog : str (file path) or DataFrame
        The dataset to treat.
    method : str or list
        'mean'     -> numeric columns filled with the column mean
        'median'   -> numeric columns filled with the column median
        'mode'     -> every column (numeric and categorical) filled with its mode
        'deletion' -> rows with any missing value removed (listwise deletion)
        'all'      -> all four above, one copy each
    dataset_name, fmt, out_dir : see dataset_io.load_dataset

    Returns
    -------
    dict {method_name: {"data": DataFrame, "path": saved file path}}
    """
    df, meta = load_dataset(exog, dataset_name, fmt, out_dir)

    methods = [method] if isinstance(method, str) else list(method)
    methods = [m.lower().strip() for m in methods]
    if "all" in methods:
        methods = list(_FUNCS)
    bad = [m for m in methods if m not in _FUNCS]
    if bad:
        raise ValueError(f"Unknown method(s) {bad}. Choose from {list(_FUNCS) + ['all']}")

    print(f"Dataset '{meta['name']}' shape {df.shape}, missing cells {int(df.isna().sum().sum())}")
    results = {}
    for m in methods:
        name = IMPUTATION_METHODS[m]
        treated = _FUNCS[m](df)
        _report(df, treated, name)
        results[name] = {"data": treated, "path": save_dataset(treated, meta, name)}
    return results


# ---------------------------------------------------------------------- #
# 1.3 Missing value removal
# ---------------------------------------------------------------------- #
def MissingValueRemoval(endog, exog, method="both", threshold=50.0,
                        dataset_name=None, fmt="csv", out_dir=None):
    """
    Parameters
    ----------
    endog : str or None
        Name of the target column in the dataset. It is never dropped by
        variable deletion, and rows with a missing target are always removed
        by listwise deletion.
    exog : str (file path) or DataFrame
        The dataset to treat.
    method : 'listwise' | 'variable' | 'both'
        listwise -> drop every row that has any missing value
        variable -> drop every column whose missing % > threshold
        both     -> two separate copies: one listwise, one variable deletion
    threshold : float
        Missing percentage above which a column is dropped (variable deletion).

    Returns
    -------
    dict {method_name: {"data": DataFrame, "path": saved file path, ...}}
    """
    df, meta = load_dataset(exog, dataset_name, fmt, out_dir)
    if endog is not None and endog not in df.columns:
        raise ValueError(f"Target column '{endog}' not found in dataset")

    m = method.lower().strip()
    if m == "both":
        methods = ["listwise", "variable"]
    elif m in REMOVAL_METHODS:
        methods = [m]
    else:
        raise ValueError("method must be 'listwise', 'variable' or 'both'")

    print(f"Dataset '{meta['name']}' shape {df.shape}, missing cells {int(df.isna().sum().sum())}")
    results = {}
    for k in methods:
        name = REMOVAL_METHODS[k]
        info = {}
        if k == "listwise":
            treated = _listwise(df)
            info["rows_removed"] = len(df) - len(treated)
            print(f"\nListwise deletion removed {info['rows_removed']} of {len(df)} rows "
                  f"({100 * info['rows_removed'] / max(len(df), 1):.2f}%)")
        else:
            pct = df.isna().mean() * 100
            drop = [c for c in pct.index[pct > threshold] if c != endog]
            treated = df.drop(columns=drop)
            info["columns_removed"] = drop
            print(f"\nVariable deletion (missing % > {threshold}) removed {len(drop)} column(s): "
                  f"{drop if drop else 'none'}")
            if endog is not None and pct[endog] > threshold:
                print(f"Note: target '{endog}' has {pct[endog]:.2f}% missing but was kept.")
        _report(df, treated, name)
        results[name] = {"data": treated, "path": save_dataset(treated, meta, name), **info}
    return results


# ---------------------------------------------------------------------- #
# 2. Constant imputation
# ---------------------------------------------------------------------- #
def ConstantImputation():
    # TODO: Constant imputation (user/domain-knowledge based constant per column,
    #       e.g. 0, "Unknown", -999).
    raise NotImplementedError("TODO: ConstantImputation")
