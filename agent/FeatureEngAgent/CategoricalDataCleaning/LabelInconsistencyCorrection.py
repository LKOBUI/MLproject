"""
Label inconsistency correction

Makes the same category written in different ways identical, e.g.
"New York", " new york ", "NEW-YORK", "New_York", "Nеw Yоrk" (unicode) -> "New York"

Steps (each can be switched off):
  - Unicode normalization (NFKC) and optional accent removal ("Café" -> "Cafe")
  - Strip leading/trailing whitespace, collapse repeated spaces
  - Replace separators (_ - . /) with a space
  - Remove leading/trailing punctuation
  - Case: 'lower' | 'upper' | 'title' | 'preserve'
    'preserve' keeps, for each group of variants, the most frequent original spelling.
"""

import re
import unicodedata

import pandas as pd

from common import as_object, categorical_columns, print_mapping


def _normalize(v, remove_accents, separators, strip_punct):
    s = unicodedata.normalize("NFKC", str(v))
    if remove_accents:
        s = "".join(ch for ch in unicodedata.normalize("NFKD", s)
                    if not unicodedata.combining(ch))
    if separators:
        s = re.sub(r"[_\-./\\]+", " ", s)
    if strip_punct:
        s = re.sub(r"^[^\w]+|[^\w]+$", "", s)
    return re.sub(r"\s+", " ", s).strip()


def LabelInconsistencyCorrection(df, columns=None, case="title", remove_accents=True,
                                 separators=True, strip_punct=True):
    """
    Returns (cleaned DataFrame copy, mappings {column: {original: corrected}})
    Missing values are left untouched.
    """
    if case not in ("lower", "upper", "title", "preserve"):
        raise ValueError("case must be 'lower', 'upper', 'title' or 'preserve'")
    out = df.copy()
    mappings = {}
    print(f"\n=== Label Inconsistency Correction (case='{case}') ===")
    for col in categorical_columns(df, columns):
        s = as_object(out[col])
        counts = s.value_counts(dropna=True)
        base = {v: _normalize(v, remove_accents, separators, strip_punct) for v in counts.index}
        key = {v: b.lower() for v, b in base.items()}       # comparison key

        if case == "preserve":
            best = {}
            for v in counts.index:                           # counts sorted by frequency
                best.setdefault(key[v], base[v])
            mapping = {v: best[key[v]] for v in counts.index}
        else:
            f = {"lower": str.lower, "upper": str.upper, "title": str.title}[case]
            mapping = {v: f(base[v]) for v in counts.index}

        out[col] = s.map(lambda v: mapping.get(v, v) if pd.notna(v) else v)
        mappings[col] = mapping
        print_mapping(col, mapping, counts.to_dict())
        print(f"    unique labels: {counts.size} -> {out[col].nunique(dropna=True)}")
    return out, mappings
