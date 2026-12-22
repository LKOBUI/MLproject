"""
Duplicate data detection (input: a pandas DataFrame)

APIs
----
ExactDuplicateDetection(df)                     rows identical in every column
PartialDuplicateDetection(df, subset=None)      rows identical after normalization
                                                (case, whitespace, numeric rounding) on chosen columns
CompositeKeyDuplication(df, key_columns)        rows sharing a key; identical vs conflicting
DuplicateIndexDetection(df)                     repeated index labels
"""

import pandas as pd


def _print_groups(df, mask, by, max_rows):
    dup = df[mask]
    if dup.empty:
        return
    if by:
        dup = dup.sort_values(by=list(by), kind="stable")
    print(f"\nDuplicate rows (showing up to {max_rows}):")
    print(dup.head(max_rows).to_string())


# ---------------------------------------------------------------------- #
def ExactDuplicateDetection(df, max_rows=20):
    """
    Rows that are identical in every column.

    Returns dict: n_duplicates (extra copies), n_rows_involved, n_groups, mask, duplicates
    """
    involved = df.duplicated(keep=False)
    extra = df.duplicated(keep="first")
    n_groups = int(df[involved].drop_duplicates().shape[0])

    print("\n=== Exact Duplicate Detection ===")
    print(f"Rows: {len(df)}")
    print(f"Duplicate rows (extra copies): {int(extra.sum())} ({100 * extra.mean():.2f}%)")
    print(f"Rows involved in duplication : {int(involved.sum())} in {n_groups} group(s)")
    if involved.any():
        counts = (df[involved].astype(str).value_counts().rename("count")
                  .reset_index().sort_values("count", ascending=False))
        print("\nDuplicate groups and their counts (top 10):")
        print(counts.head(10).to_string(index=False))
        _print_groups(df, involved, list(df.columns), max_rows)
    else:
        print("No exact duplicates found.")
    return {"n_duplicates": int(extra.sum()), "n_rows_involved": int(involved.sum()),
            "n_groups": n_groups, "mask": involved, "duplicates": df[involved]}


# ---------------------------------------------------------------------- #
def _normalize(df, ignore_case, strip_whitespace, round_decimals):
    out = df.copy()
    for c in out.columns:
        s = out[c]
        if pd.api.types.is_numeric_dtype(s) and round_decimals is not None:
            out[c] = s.round(round_decimals)
        elif s.dtype == object or pd.api.types.is_string_dtype(s):
            s = s.astype("string")
            if strip_whitespace:
                s = s.str.strip().str.replace(r"\s+", " ", regex=True)
            if ignore_case:
                s = s.str.lower()
            out[c] = s
    return out


def PartialDuplicateDetection(df, subset=None, exclude=None, ignore_case=True,
                              strip_whitespace=True, round_decimals=None, max_rows=20):
    """
    Rows that match on a subset of columns and/or after light normalization,
    e.g. "John  Smith" vs "john smith", or the same record with a different ID/timestamp.

    Parameters
    ----------
    subset : list or None      columns to compare (None = all columns minus `exclude`)
    exclude : list or None     columns to ignore (IDs, timestamps, row numbers)
    ignore_case, strip_whitespace : normalize text before comparing
    round_decimals : int or None  round numeric columns before comparing

    Returns dict: n_duplicates, n_rows_involved, n_new_vs_exact, columns_compared, mask, duplicates
    """
    cols = list(subset) if subset is not None else list(df.columns)
    if exclude:
        cols = [c for c in cols if c not in set(exclude)]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Columns not found: {missing}")

    norm = _normalize(df[cols], ignore_case, strip_whitespace, round_decimals)
    involved = norm.duplicated(keep=False)
    extra = norm.duplicated(keep="first")
    exact = df.duplicated(keep=False)
    new_only = involved & ~exact

    print("\n=== Partial Duplicate Detection ===")
    print(f"Columns compared: {cols}")
    print(f"Normalization: ignore_case={ignore_case}, strip_whitespace={strip_whitespace}, "
          f"round_decimals={round_decimals}")
    print(f"Duplicate rows (extra copies): {int(extra.sum())} ({100 * extra.mean():.2f}%)")
    print(f"Rows involved in duplication : {int(involved.sum())}")
    print(f"Rows that are partial but NOT exact duplicates: {int(new_only.sum())}")
    if involved.any():
        view = df[involved].assign(_group=norm[involved].astype(str).agg("|".join, axis=1))
        view["_group"] = view["_group"].factorize()[0] + 1
        print(f"\nDuplicate rows grouped (showing up to {max_rows}):")
        print(view.sort_values("_group", kind="stable").head(max_rows).to_string())
    else:
        print("No partial duplicates found.")
    return {"n_duplicates": int(extra.sum()), "n_rows_involved": int(involved.sum()),
            "n_new_vs_exact": int(new_only.sum()), "columns_compared": cols,
            "mask": involved, "duplicates": df[involved]}


# ---------------------------------------------------------------------- #
def CompositeKeyDuplication(df, key_columns, max_rows=20):
    """
    Rows that share the same composite key (e.g. [customer_id, order_date]).
    Splits key groups into:
        identical   -> all non-key values equal (safe to drop)
        conflicting -> non-key values differ (need resolving); conflicting columns listed

    Returns dict: n_duplicate_keys, n_rows_involved, identical_keys, conflicting_keys,
                  conflict_columns (column -> number of conflicting keys), mask, duplicates
    """
    key_columns = [key_columns] if isinstance(key_columns, str) else list(key_columns)
    missing = [c for c in key_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Key columns not found: {missing}")

    involved = df.duplicated(subset=key_columns, keep=False)
    dup = df[involved]
    other = [c for c in df.columns if c not in key_columns]

    identical, conflicting, conflict_cols = [], [], {}
    for key, g in dup.groupby(key_columns, dropna=False, sort=False):
        differing = [c for c in other if g[c].nunique(dropna=False) > 1]
        (conflicting if differing else identical).append(key)
        for c in differing:
            conflict_cols[c] = conflict_cols.get(c, 0) + 1
    n_keys = len(identical) + len(conflicting)

    print("\n=== Composite Key Duplication ===")
    print(f"Key columns: {key_columns}")
    print(f"Unique keys: {df[key_columns].drop_duplicates().shape[0]} of {len(df)} rows")
    print(f"Duplicated keys: {n_keys}  (rows involved: {int(involved.sum())})")
    print(f"  - identical records  : {len(identical)} key(s)")
    print(f"  - conflicting records: {len(conflicting)} key(s)")
    if conflict_cols:
        print("Columns causing conflicts (number of keys):")
        for c, n in sorted(conflict_cols.items(), key=lambda t: -t[1]):
            print(f"  {c}: {n}")
    if involved.any():
        _print_groups(df, involved, key_columns, max_rows)
    else:
        print("Key is unique — no composite key duplication.")
    return {"n_duplicate_keys": n_keys, "n_rows_involved": int(involved.sum()),
            "identical_keys": identical, "conflicting_keys": conflicting,
            "conflict_columns": conflict_cols, "mask": involved, "duplicates": dup}


# ---------------------------------------------------------------------- #
def DuplicateIndexDetection(df, max_rows=20):
    """
    Repeated index labels (common after concat/append without ignore_index=True).

    Returns dict: n_duplicate_labels, n_rows_involved, labels, mask, duplicates
    """
    involved = df.index.duplicated(keep=False)
    labels = df.index[involved].unique().tolist()

    print("\n=== Duplicate Index Detection ===")
    print(f"Index is unique: {df.index.is_unique}")
    print(f"Duplicated index labels: {len(labels)}  (rows involved: {int(involved.sum())})")
    if involved.any():
        counts = pd.Series(df.index[involved]).value_counts()
        print("\nLabel counts (top 10):")
        print(counts.head(10).to_string())
        same = int(sum(not df.loc[[l]].duplicated(keep=False).all() for l in labels))
        print(f"Labels whose rows differ in content: {same} "
              "(different records sharing a label -> reset the index, don't drop)")
        print(f"\nRows with duplicated index (showing up to {max_rows}):")
        print(df[involved].sort_index(kind="stable").head(max_rows).to_string())
    else:
        print("No duplicate index labels.")
    return {"n_duplicate_labels": len(labels), "n_rows_involved": int(involved.sum()),
            "labels": labels, "mask": pd.Series(involved, index=df.index),
            "duplicates": df[involved]}
