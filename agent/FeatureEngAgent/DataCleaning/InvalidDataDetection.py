"""
Invalid data detection: where in the complete dataset a value is missing or invalid.

A cell is reported when it is:
    nan                 already NaN / None when the file was read (listed in nan_row_ids)
    infinite            +inf or -inf in a numeric column
    empty               an empty or blank text cell
    placeholder         a token that means "missing": "?", "n/a", "unknown", "null", "-", ...
                        (case-insensitive; DEFAULT_TOKENS = the list of
                        CategoricalDataCleaning/UnknownCategoryHandling.py, or your own list)
    special_characters  a value with no letter and no digit: "*", "#", "$", "@", "!!", "...", ...
    not_a_number        in a numeric column only: a value that does not parse as a number,
                        e.g. "12a", "abc". Formatting such as "1,200", "$5", "45%", "(3)" is
                        valid: it parses after the same cleaning convert_feature_types uses.

Numeric column = numeric dtype, or text whose values (after removing the cells above) parse as
numbers in at least numeric_ratio of the cases (default 0.95, NUMERIC_PARSE_RATIO).
Categorical / text column = everything else. Values with letters or digits and some special
characters ("admin.", "blue-collar", "A/5 21171", "Braund, Mr. Owen") are valid there.

APIs
----
InvalidDataDetection(df, tokens=None, numeric_ratio=0.95, columns=None)
    Returns (blanked, report)
    blanked : copy of df with every reported cell set to NaN (types are not converted)
    report  : {column: {"kind_of_column": "numeric" | "categorical",
                        "nan_row_ids": [...],                       cells NaN when read
                        "invalid_values": {value: {"kind": ..., "count": n, "row_ids": [...]}},
                        "invalid_row_ids": [...],                   all invalid cells (not nan)
                        "invalid_total": n,
                        "missing_or_invalid_row_ids": [...]}}       nan + invalid
    The row ids are the index labels of df (row_id in the pipeline), never positions.
"""

import re

import numpy as np
import pandas as pd

_NUM_CLEAN = re.compile(r"[,\s$€£₹%]")            # same cleaning as convert_feature_types
_HAS_ALNUM = re.compile(r"[A-Za-z0-9]")


# Same list as DEFAULT_UNKNOWN_TOKENS in CategoricalDataCleaning/UnknownCategoryHandling.py
# (copied: that module imports a sibling helper, so it cannot be loaded from here on its own).
DEFAULT_TOKENS = [
    "", "unknown", "unk", "n/a", "na", "n.a.", "nan", "none", "null", "nil", "?", "??",
    "-", "--", "missing", "not available", "not known", "undefined", "unspecified",
    "not applicable", "#n/a", "tbd", "other/unknown",
]


def _parses(values):
    """True where a text value is a number after removing , $ % spaces and (x) -> -x."""
    clean = values.astype(str).str.replace(_NUM_CLEAN, "", regex=True)
    clean = clean.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    return pd.to_numeric(clean, errors="coerce").notna()


def _label(value):
    v = str(value)
    if v == "":
        return "(empty)"
    if v.strip() == "":
        return "(blank)"
    return v


def _ids(index):
    return [int(i) if isinstance(i, (int, np.integer)) else i for i in index]


def InvalidDataDetection(df, tokens=None, numeric_ratio=0.95, columns=None):
    tokens = {str(t).strip().lower() for t in (tokens if tokens is not None else DEFAULT_TOKENS)}
    cols = list(df.columns) if columns is None else ([columns] if isinstance(columns, str) else list(columns))
    blanked = df.copy()
    report = {}
    for col in cols:
        s = df[col]
        is_nan = s.isna()
        values = {}                                   # value label -> (kind, mask)
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            kind_of_column = "numeric"
            inf = s.isin([np.inf, -np.inf])
            if inf.any():
                values["inf"] = ("infinite", inf)
        elif pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            text = s.astype(str).where(~is_nan, "")
            stripped, low = text.str.strip(), text.str.strip().str.lower()
            empty = ~is_nan & (stripped == "")
            placeholder = ~is_nan & ~empty & low.isin(tokens)
            special = ~is_nan & ~empty & ~placeholder & ~stripped.str.contains(_HAS_ALNUM)
            rest = ~is_nan & ~empty & ~placeholder & ~special
            parses = _parses(stripped[rest]) if rest.any() else pd.Series(dtype=bool)
            numeric = bool(rest.any()) and parses.mean() >= numeric_ratio
            kind_of_column = "numeric" if numeric else "categorical"
            not_num = pd.Series(False, index=s.index)
            if numeric:
                not_num.loc[parses.index[~parses]] = True
            for kind, mask in (("empty", empty), ("placeholder", placeholder),
                               ("special_characters", special), ("not_a_number", not_num)):
                for v, idx in s[mask].groupby(text[mask]).groups.items():
                    m = pd.Series(s.index.isin(idx), index=s.index)
                    values[_label(v)] = (kind, m)
        else:                                          # bool, datetime, category: only NaN counts
            kind_of_column = "categorical" if not pd.api.types.is_datetime64_any_dtype(s) else "datetime"

        invalid = pd.Series(False, index=s.index)
        out_values = {}
        for v, (kind, m) in sorted(values.items(), key=lambda kv: -int(kv[1][1].sum())):
            invalid |= m
            out_values[v] = {"kind": kind, "count": int(m.sum()), "row_ids": _ids(s.index[m])}
        if invalid.any():
            blanked[col] = s.mask(invalid)
        report[col] = {
            "kind_of_column": kind_of_column,
            "nan_row_ids": _ids(s.index[is_nan]),
            "invalid_values": out_values,
            "invalid_row_ids": _ids(s.index[invalid]),
            "invalid_total": int(invalid.sum()),
            "missing_or_invalid_row_ids": _ids(s.index[is_nan | invalid]),
        }

    n_cells = sum(r["invalid_total"] + len(r["nan_row_ids"]) for r in report.values())
    print(f"\n=== Invalid Data Detection ({len(cols)} columns, {n_cells} missing or invalid cells) ===")
    for col, r in report.items():
        if r["nan_row_ids"] or r["invalid_total"]:
            found = {v: f"{d['count']} {d['kind']}" for v, d in r["invalid_values"].items()}
            print(f"  {col} ({r['kind_of_column']}): NaN {len(r['nan_row_ids'])}, invalid {r['invalid_total']} {found}")
    return blanked, report


if __name__ == "__main__":
    demo = pd.DataFrame({
        "weight": ["3504", "*", "3433", "#", "1,200", "$5", "12a", ""],
        "job": ["admin.", "blue-collar", "unknown", "?", "--", "@", "technician", None],
        "age": [22.0, np.nan, 35.0, np.inf, 40.0, 41.0, 42.0, 43.0],
    })
    # 4 of the 5 other weight values are numbers (80%), so numeric_ratio=0.8 here; default 0.95
    blanked, report = InvalidDataDetection(demo, numeric_ratio=0.8)
    print(blanked)
