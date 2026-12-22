"""
Feature Type Identification

Classifies every column of a DataFrame into one of five feature types:
    1. Numerical    continuous or discrete numbers (also numbers stored as text,
                    e.g. "1,200", "$35", "12%")
    2. Categorical  a limited set of labels (strings, pandas category, or
                    low-cardinality integer codes such as 1/2/3)
    3. Boolean      exactly two values from a yes/no vocabulary
                    (True/False, 1/0, yes/no, y/n, t/f, on/off)
    4. DateTime     datetime dtype or text that parses as dates
    5. Text         free text: long strings with several words and mostly unique values
A column that is entirely missing is reported as "Unknown".

APIs
----
FeatureTypeIdentification(df, ...)        -> report DataFrame (one row per column), printed
get_columns_by_type(report, feature_type) -> list of column names
convert_feature_types(df, report)         -> copy of df cast to the detected types
"""

import re
import warnings

import numpy as np
import pandas as pd

FEATURE_TYPES = ["Numerical", "Categorical", "Boolean", "DateTime", "Text"]

BOOL_TRUE = {"true", "t", "yes", "y", "1", "1.0", "on"}
BOOL_FALSE = {"false", "f", "no", "n", "0", "0.0", "off"}

_DATE_HINT = re.compile(
    r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}"                    # 2024-01-31, 31/01/2024
    r"|\d{1,2}:\d{2}"                                     # 13:45
    r"|\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"   # 15 Mar 2023
    r"|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,4}",  # Mar 15, 2023
    re.IGNORECASE)
_NUM_CLEAN = re.compile(r"[,\s$€£₹%]")


# ---------------------------------------------------------------------- #
# Individual checks
# ---------------------------------------------------------------------- #
def _sample(s, n):
    s = s.dropna()
    return s.sample(n, random_state=0) if len(s) > n else s


def is_boolean(s):
    """True if the column holds exactly two values from the yes/no vocabulary."""
    if pd.api.types.is_bool_dtype(s):
        return True
    vals = s.dropna().unique()
    if len(vals) != 2:
        return False
    low = {str(v).strip().lower() for v in vals}
    return len(low & BOOL_TRUE) == 1 and len(low & BOOL_FALSE) == 1


def datetime_parse_ratio(s, sample_size=500):
    """Share of non-missing values that parse as dates (text columns only)."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return 1.0
    if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
        return 0.0
    smp = _sample(s, sample_size).astype(str).str.strip()
    if smp.empty:
        return 0.0
    if smp.str.contains(_DATE_HINT).mean() < 0.8:          # avoid parsing plain numbers/words
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(smp, errors="coerce", format="mixed")
    return float(parsed.notna().mean())


def numeric_parse_ratio(s, sample_size=500):
    """Share of non-missing text values that parse as numbers after removing , $ % etc."""
    if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
        return 0.0
    smp = _sample(s, sample_size).astype(str).str.replace(_NUM_CLEAN, "", regex=True)
    smp = smp.str.replace(r"^\((.*)\)$", r"-\1", regex=True)   # (123) -> -123
    if smp.empty:
        return 0.0
    return float(pd.to_numeric(smp, errors="coerce").notna().mean())


def text_stats(s, sample_size=1000):
    smp = _sample(s, sample_size).astype(str)
    if smp.empty:
        return 0.0, 0.0
    return float(smp.str.len().mean()), float(smp.str.split().str.len().mean())


# ---------------------------------------------------------------------- #
# Main API
# ---------------------------------------------------------------------- #
def _classify(s, max_categorical_unique, categorical_unique_ratio, text_min_words,
              text_min_length, text_unique_ratio, datetime_threshold, numeric_threshold):
    n = int(s.notna().sum())
    nunique = int(s.nunique(dropna=True))
    ratio = nunique / n if n else 0.0

    if n == 0:
        return "Unknown", "all missing", "column has no values"

    # 3. Boolean (checked first: 0/1 and yes/no columns are boolean, not numeric/categorical)
    if is_boolean(s):
        return "Boolean", "binary", "two values from yes/no vocabulary"

    # 4. DateTime
    if pd.api.types.is_datetime64_any_dtype(s):
        return "DateTime", "datetime dtype", "datetime64 dtype"
    if isinstance(s.dtype, pd.PeriodDtype) or pd.api.types.is_timedelta64_dtype(s):
        return "DateTime", "period/timedelta", str(s.dtype)

    # 2. Categorical (explicit pandas category)
    if isinstance(s.dtype, pd.CategoricalDtype):
        sub = "ordinal" if s.cat.ordered else "nominal"
        return "Categorical", sub, "pandas category dtype"

    # 1. Numerical (numeric dtype)
    if pd.api.types.is_numeric_dtype(s):
        vals = s.dropna()
        is_int = bool(np.all(np.mod(vals, 1) == 0))
        if is_int and nunique <= max_categorical_unique and ratio <= categorical_unique_ratio:
            return ("Categorical", "numeric-coded",
                    f"integer with only {nunique} unique values ({ratio:.1%} of rows)")
        sub = "discrete" if is_int else "continuous"
        return "Numerical", sub, f"{s.dtype} dtype, {nunique} unique values"

    # object / string columns
    dt_ratio = datetime_parse_ratio(s)
    if dt_ratio >= datetime_threshold:
        return "DateTime", "stored as text", f"{dt_ratio:.0%} of values parse as dates"

    num_ratio = numeric_parse_ratio(s)
    if num_ratio >= numeric_threshold:
        return "Numerical", "stored as text", f"{num_ratio:.0%} of values parse as numbers"

    avg_len, avg_words = text_stats(s)
    if (avg_words >= text_min_words or avg_len >= text_min_length) and ratio >= text_unique_ratio:
        return ("Text", "free text",
                f"avg {avg_words:.1f} words / {avg_len:.0f} chars, {ratio:.0%} unique")

    if ratio >= 0.95 and n > max_categorical_unique:
        return "Categorical", "identifier-like", f"{ratio:.0%} unique short strings (ID?)"
    if nunique > 50:
        return "Categorical", "high cardinality", f"{nunique} unique labels"
    return "Categorical", "nominal", f"{nunique} unique labels"


def FeatureTypeIdentification(df, max_categorical_unique=10, categorical_unique_ratio=0.05,
                              text_min_words=3, text_min_length=30, text_unique_ratio=0.5,
                              datetime_threshold=0.9, numeric_threshold=0.95, verbose=True):
    """
    Parameters
    ----------
    df : DataFrame
    max_categorical_unique : integer columns with at most this many unique values ...
    categorical_unique_ratio : ... and at most this share of unique values are Categorical
    text_min_words, text_min_length : average words / characters for a string column to be Text
    text_unique_ratio : a Text column must also be at least this unique
    datetime_threshold : share of values that must parse as dates for text -> DateTime
    numeric_threshold : share of values that must parse as numbers for text -> Numerical

    Returns
    -------
    report : DataFrame indexed by column with feature_type, subtype, dtype, n_unique,
             unique_%, missing_%, sample_values, reason
    """
    rows = []
    for col in df.columns:
        s = df[col]
        ftype, sub, reason = _classify(s, max_categorical_unique, categorical_unique_ratio,
                                       text_min_words, text_min_length, text_unique_ratio,
                                       datetime_threshold, numeric_threshold)
        n = int(s.notna().sum())
        nunique = int(s.nunique(dropna=True))
        sample = s.dropna().unique()[:3]
        rows.append({
            "column": col, "feature_type": ftype, "subtype": sub, "dtype": str(s.dtype),
            "n_unique": nunique, "unique_%": round(100 * nunique / n, 2) if n else 0.0,
            "missing_%": round(100 * s.isna().mean(), 2),
            "sample_values": ", ".join(str(v)[:25] for v in sample), "reason": reason,
        })
    report = pd.DataFrame(rows).set_index("column")

    if verbose:
        print("\n=== Feature Type Identification ===")
        print(f"Rows: {len(df)}, Columns: {df.shape[1]}")
        with pd.option_context("display.max_colwidth", 45, "display.width", 200):
            print(report.to_string())
        print("\n--- Summary ---")
        for t in FEATURE_TYPES + ["Unknown"]:
            cols = report.index[report["feature_type"] == t].tolist()
            if cols or t != "Unknown":
                print(f"{t:12s}: {len(cols):3d}  {cols}")
        stored = report.index[report["subtype"] == "stored as text"].tolist()
        coded = report.index[report["subtype"] == "numeric-coded"].tolist()
        ids = report.index[report["subtype"] == "identifier-like"].tolist()
        if stored:
            print(f"\nNote: {stored} are stored as text — convert with convert_feature_types().")
        if coded:
            print(f"Note: {coded} are integers treated as Categorical codes — check this is right.")
        if ids:
            print(f"Note: {ids} look like identifiers — usually excluded from modelling.")
    return report


# ---------------------------------------------------------------------- #
# Helpers
# ---------------------------------------------------------------------- #
def get_columns_by_type(report, feature_type):
    """Column names of one feature type, e.g. get_columns_by_type(report, 'Numerical')."""
    if feature_type not in FEATURE_TYPES + ["Unknown"]:
        raise ValueError(f"feature_type must be one of {FEATURE_TYPES + ['Unknown']}")
    return report.index[report["feature_type"] == feature_type].tolist()


def convert_feature_types(df, report):
    """
    Return a copy of df with each column cast to its detected type:
      Numerical -> float/int (text cleaned of , $ % etc.)   Boolean  -> pandas 'boolean'
      DateTime  -> datetime64                               Categorical -> 'category'
      Text      -> pandas 'string'
    """
    out = df.copy()
    for col, r in report.iterrows():
        s = out[col]
        t = r["feature_type"]
        try:
            if t == "Numerical" and not pd.api.types.is_numeric_dtype(s):
                clean = s.astype(str).str.replace(_NUM_CLEAN, "", regex=True)
                clean = clean.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
                out[col] = pd.to_numeric(clean.where(s.notna()), errors="coerce")
            elif t == "Boolean" and not pd.api.types.is_bool_dtype(s):
                low = s.astype(str).str.strip().str.lower()
                out[col] = low.map(lambda v: True if v in BOOL_TRUE else
                                   (False if v in BOOL_FALSE else pd.NA)) \
                              .where(s.notna()).astype("boolean")
            elif t == "DateTime" and not pd.api.types.is_datetime64_any_dtype(s) \
                    and r["subtype"] == "stored as text":
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    out[col] = pd.to_datetime(s, errors="coerce", format="mixed")
            elif t == "Categorical" and r["subtype"] != "identifier-like":
                out[col] = s.astype("category")
            elif t == "Text":
                out[col] = s.astype("string")
        except Exception as e:                       # keep the column unchanged on failure
            print(f"Could not convert '{col}' to {t}: {e}")
    return out
