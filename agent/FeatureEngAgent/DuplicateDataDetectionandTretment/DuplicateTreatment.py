"""
Duplicate data treatment (input: a pandas DataFrame)

APIs
----
RemoveDuplicates(df, subset)                  drop EVERY copy of a duplicated row
KeepFirst(df, subset)                         keep the first occurrence
KeepLast(df, subset)                          keep the last occurrence
AggregateDuplicates(df, key_columns, agg)     collapse each key group into one row
ResolveConflictingRecords(df, key_columns, strategy)
                                              pick/compose one row per key by a rule
DuplicateTreatment(df, method, ...)           dispatcher; method name or 'all'

Each treatment saves a copy named <dataset name>_<method>.<fmt>.
`subset` = columns that define a duplicate (None = all columns).
"""

import os

import pandas as pd


def _save(df, dataset_name, method, fmt, out_dir):
    out_dir = out_dir or os.getcwd()
    os.makedirs(out_dir, exist_ok=True)
    fmt = fmt.lower().lstrip(".")
    path = os.path.join(out_dir, f"{dataset_name}_{method}.{fmt}")
    writers = {
        "csv": lambda: df.to_csv(path, index=False),
        "tsv": lambda: df.to_csv(path, sep="\t", index=False),
        "xlsx": lambda: df.to_excel(path, index=False),
        "parquet": lambda: df.to_parquet(path, index=False),
        "json": lambda: df.to_json(path, orient="records", indent=2),
        "feather": lambda: df.reset_index(drop=True).to_feather(path),
        "pkl": lambda: df.to_pickle(path),
    }
    if fmt not in writers:
        raise ValueError(f"Unsupported format '{fmt}'. Choose from {list(writers)}")
    writers[fmt]()
    print(f"Saved: {path}  (shape {df.shape})")
    return path


def _report(before, after, method):
    print(f"\n--- {method} ---")
    print(f"Rows: {len(before)} -> {len(after)} (removed {len(before) - len(after)})")


def _keys(key_columns, df):
    key_columns = [key_columns] if isinstance(key_columns, str) else list(key_columns)
    missing = [c for c in key_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Key columns not found: {missing}")
    return key_columns


# ---------------------------------------------------------------------- #
def RemoveDuplicates(df, subset=None, dataset_name="dataset", fmt="csv", out_dir=None):
    """Drop all rows that have a duplicate (no copy kept)."""
    out = df.drop_duplicates(subset=subset, keep=False).reset_index(drop=True)
    _report(df, out, "RemoveDuplicates")
    return {"data": out, "path": _save(out, dataset_name, "RemoveDuplicates", fmt, out_dir)}


def KeepFirst(df, subset=None, dataset_name="dataset", fmt="csv", out_dir=None):
    """Keep the first occurrence of each duplicate group."""
    out = df.drop_duplicates(subset=subset, keep="first").reset_index(drop=True)
    _report(df, out, "KeepFirst")
    return {"data": out, "path": _save(out, dataset_name, "KeepFirst", fmt, out_dir)}


def KeepLast(df, subset=None, dataset_name="dataset", fmt="csv", out_dir=None):
    """Keep the last occurrence of each duplicate group (e.g. the latest update)."""
    out = df.drop_duplicates(subset=subset, keep="last").reset_index(drop=True)
    _report(df, out, "KeepLast")
    return {"data": out, "path": _save(out, dataset_name, "KeepLast", fmt, out_dir)}


# ---------------------------------------------------------------------- #
def AggregateDuplicates(df, key_columns, agg=None, numeric_agg="mean", other_agg="first",
                        dataset_name="dataset", fmt="csv", out_dir=None):
    """
    Collapse every key group into one row.

    agg : dict or None   per-column rule, e.g. {"amount": "sum", "date": "max"}
    numeric_agg : rule for numeric columns not in `agg` (mean, sum, median, max, min, ...)
    other_agg   : rule for non-numeric columns not in `agg` (first, last, ...)
    Adds a 'duplicate_count' column with the group size.
    """
    keys = _keys(key_columns, df)
    rules = {}
    for c in df.columns:
        if c in keys:
            continue
        rules[c] = (agg or {}).get(c, numeric_agg if pd.api.types.is_numeric_dtype(df[c])
                                  else other_agg)
    g = df.groupby(keys, dropna=False, sort=False)
    out = g.agg(rules).reset_index() if rules else g.size().reset_index().iloc[:, :-1]
    out["duplicate_count"] = g.size().values
    _report(df, out, "AggregateDuplicates")
    print(f"Aggregation rules: {rules}")
    return {"data": out, "path": _save(out, dataset_name, "AggregateDuplicates", fmt, out_dir)}


# ---------------------------------------------------------------------- #
def _most_frequent(s):
    m = s.mode(dropna=True)
    return m.iloc[0] if not m.empty else s.iloc[0]


def ResolveConflictingRecords(df, key_columns, strategy="most_complete", order_by=None,
                              column_rules=None, dataset_name="dataset", fmt="csv",
                              out_dir=None):
    """
    One row per key when records with the same key disagree.

    strategy:
      'most_complete' -> keep the row with the fewest missing values
      'latest'        -> keep the row with the largest `order_by` value (e.g. updated_at)
      'earliest'      -> keep the row with the smallest `order_by` value
      'most_frequent' -> build the row column by column from the most common value
      'combine'       -> first non-missing value per column (fills gaps across copies)
    column_rules : dict, optional, column -> rule applied after the strategy,
                   e.g. {"amount": "max", "status": "last"}
    """
    keys = _keys(key_columns, df)
    other = [c for c in df.columns if c not in keys]
    s = strategy.lower()

    if s == "most_complete":
        tmp = df.assign(_n=df.isna().sum(axis=1), _pos=range(len(df)))
        out = (tmp.sort_values(["_n", "_pos"]).drop_duplicates(keys, keep="first")
               .sort_values("_pos").drop(columns=["_n", "_pos"]))
    elif s in ("latest", "earliest"):
        if order_by is None or order_by not in df.columns:
            raise ValueError(f"strategy '{s}' needs order_by=<existing column>")
        tmp = df.assign(_pos=range(len(df)))
        out = (tmp.sort_values(order_by, kind="stable", na_position="first")
                  .drop_duplicates(keys, keep="last" if s == "latest" else "first")
                  .sort_values("_pos").drop(columns="_pos"))
    elif s == "most_frequent":
        out = df.groupby(keys, dropna=False, sort=False)[other].agg(_most_frequent).reset_index()
    elif s == "combine":
        out = df.groupby(keys, dropna=False, sort=False)[other].first().reset_index()
    else:
        raise ValueError("strategy must be most_complete, latest, earliest, most_frequent or combine")

    if column_rules:
        g = df.groupby(keys, dropna=False, sort=False)
        override = g.agg(column_rules).reset_index()
        out = out.drop(columns=list(column_rules)).merge(override, on=keys, how="left")
        out = out[df.columns]

    out = out.reset_index(drop=True)
    n_conflict = sum(any(g[c].nunique(dropna=False) > 1 for c in other)
                     for _, g in df[df.duplicated(keys, keep=False)]
                     .groupby(keys, dropna=False, sort=False))
    _report(df, out, "ResolveConflictingRecords")
    print(f"Strategy: {strategy}{f' (order_by={order_by})' if order_by else ''}; "
          f"conflicting keys resolved: {n_conflict}"
          f"{f'; column rules: {column_rules}' if column_rules else ''}")
    return {"data": out,
            "path": _save(out, dataset_name, "ResolveConflictingRecords", fmt, out_dir)}


# ---------------------------------------------------------------------- #
_METHODS = {
    "remove": "RemoveDuplicates", "removeduplicates": "RemoveDuplicates",
    "keepfirst": "KeepFirst", "first": "KeepFirst",
    "keeplast": "KeepLast", "last": "KeepLast",
    "aggregate": "AggregateDuplicates", "aggregateduplicates": "AggregateDuplicates",
    "resolve": "ResolveConflictingRecords", "resolveconflictingrecords": "ResolveConflictingRecords",
}


def DuplicateTreatment(df, method, subset=None, key_columns=None, dataset_name="dataset",
                       fmt="csv", out_dir=None, **kwargs):
    """
    Run the treatment(s) named by `method`: a name, a list, or 'all'.
    Accepted names (case/space-insensitive): Remove duplicates, Keep first, Keep last,
    Aggregate duplicates, Resolve conflicting records.
    key_columns is required for aggregate/resolve; if not given, `subset` is used.
    Extra kwargs go to AggregateDuplicates / ResolveConflictingRecords.
    """
    names = [method] if isinstance(method, str) else list(method)
    if any(n.lower() == "all" for n in names):
        names = ["RemoveDuplicates", "KeepFirst", "KeepLast", "AggregateDuplicates",
                 "ResolveConflictingRecords"]
    canon = []
    for n in names:
        k = _METHODS.get(n.lower().replace(" ", "").replace("_", ""), n)
        if k not in _METHODS.values():
            raise ValueError(f"Unknown method '{n}'")
        canon.append(k)

    keys = key_columns or subset
    common = dict(dataset_name=dataset_name, fmt=fmt, out_dir=out_dir)
    results = {}
    for k in canon:
        if k in ("AggregateDuplicates", "ResolveConflictingRecords") and not keys:
            raise ValueError(f"{k} needs key_columns (or subset)")
        if k == "RemoveDuplicates":
            results[k] = RemoveDuplicates(df, subset, **common)
        elif k == "KeepFirst":
            results[k] = KeepFirst(df, subset, **common)
        elif k == "KeepLast":
            results[k] = KeepLast(df, subset, **common)
        elif k == "AggregateDuplicates":
            agg_kw = {x: kwargs[x] for x in ("agg", "numeric_agg", "other_agg") if x in kwargs}
            results[k] = AggregateDuplicates(df, keys, **agg_kw, **common)
        else:
            res_kw = {x: kwargs[x] for x in ("strategy", "order_by", "column_rules") if x in kwargs}
            results[k] = ResolveConflictingRecords(df, keys, **res_kw, **common)
    return results
