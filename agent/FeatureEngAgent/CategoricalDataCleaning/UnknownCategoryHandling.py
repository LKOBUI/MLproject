"""
Unknown category handling

1. Placeholder tokens that mean "unknown" ('N/A', '?', 'none', '-', 'unknown', ...)
   are detected case-insensitively.
2. Optionally, values not in a known set of categories (e.g. categories seen in
   training data but not in test data) are treated as unknown.
3. Unknowns and real missing values are then handled by `strategy`:
     'label' -> replace with a single label (default 'Unknown')
     'nan'   -> replace with NaN (for later imputation)
     'mode'  -> replace with the most frequent known category
"""

import numpy as np
import pandas as pd

from common import as_object, categorical_columns

DEFAULT_UNKNOWN_TOKENS = [
    "", "unknown", "unk", "n/a", "na", "n.a.", "nan", "none", "null", "nil", "?", "??",
    "-", "--", "missing", "not available", "not known", "undefined", "unspecified",
    "not applicable", "#n/a", "tbd", "other/unknown",
]


def UnknownCategoryHandling(df, columns=None, strategy="label", unknown_label="Unknown",
                            unknown_tokens=None, known_categories=None,
                            include_missing=True):
    """
    Parameters
    ----------
    df : DataFrame
    columns : list or None (None = all object/category/string columns)
    strategy : 'label' | 'nan' | 'mode'
    unknown_tokens : list or None   extra/override placeholder tokens (case-insensitive)
    known_categories : dict or None {column: [allowed categories]}; anything else -> unknown
    include_missing : also treat real NaN/None as unknown (for 'label' and 'mode')

    Returns (cleaned DataFrame copy, report DataFrame)
    """
    if strategy not in ("label", "nan", "mode"):
        raise ValueError("strategy must be 'label', 'nan' or 'mode'")
    tokens = {t.strip().lower() for t in (unknown_tokens or DEFAULT_UNKNOWN_TOKENS)}
    out = df.copy()
    rows = []
    print(f"\n=== Unknown Category Handling (strategy='{strategy}') ===")
    for col in categorical_columns(df, columns):
        s = as_object(out[col])
        norm = s.astype(str).str.strip().str.lower()
        is_token = s.notna() & norm.isin(tokens)
        is_unseen = pd.Series(False, index=s.index)
        if known_categories and col in known_categories:
            allowed = set(known_categories[col])
            is_unseen = s.notna() & ~is_token & ~s.isin(allowed)
        is_nan = s.isna()
        target = is_token | is_unseen | (is_nan if include_missing else False)

        if strategy == "label":
            fill = unknown_label
        elif strategy == "nan":
            fill = np.nan
        else:
            known = s[~target & s.notna()]
            fill = known.mode().iloc[0] if not known.empty else unknown_label
        s[target] = fill
        out[col] = s

        found = sorted(df.loc[is_token, col].astype(str).unique().tolist())
        unseen = sorted(df.loc[is_unseen, col].astype(str).unique().tolist())
        rows.append({"column": col, "placeholder_tokens": int(is_token.sum()),
                     "unseen_categories": int(is_unseen.sum()), "missing": int(is_nan.sum()),
                     "replaced": int(target.sum()), "replaced_with": fill,
                     "tokens_found": found, "unseen_values": unseen})
        print(f"  {col}: tokens={int(is_token.sum())} {found if found else ''} | "
              f"unseen={int(is_unseen.sum())} {unseen[:10] if unseen else ''} | "
              f"missing={int(is_nan.sum())} -> replaced {int(target.sum())} with {fill!r}")
    return out, pd.DataFrame(rows)
