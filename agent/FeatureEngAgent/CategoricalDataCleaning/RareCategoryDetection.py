"""
Rare category detection

A category is rare when its share of non-missing rows is below `min_freq`
(default 1%) or its count is below `min_count`.

action:
  'flag'  -> only report rare categories (data unchanged)
  'group' -> replace rare categories with `other_label` (default 'Other')
             If only one category is rare, it is left alone (grouping one label
             into 'Other' adds nothing) unless group_single=True.
"""

import pandas as pd

from common import as_object, categorical_columns


def RareCategoryDetection(df, columns=None, min_freq=0.01, min_count=None, action="flag",
                          other_label="Other", group_single=False):
    """
    Returns (DataFrame copy (changed only if action='group'), report DataFrame)
    """
    if action not in ("flag", "group"):
        raise ValueError("action must be 'flag' or 'group'")
    out = df.copy()
    rows = []
    rule = f"freq < {min_freq:.2%}" + (f" or count < {min_count}" if min_count else "")
    print(f"\n=== Rare Category Detection ({rule}, action='{action}') ===")
    for col in categorical_columns(df, columns):
        s = as_object(out[col])
        counts = s.value_counts(dropna=True)
        freq = counts / counts.sum() if counts.sum() else counts
        rare_mask = freq < min_freq
        if min_count:
            rare_mask |= counts < min_count
        rare = counts[rare_mask]

        for v, c in rare.items():
            rows.append({"column": col, "category": v, "count": int(c),
                         "frequency_%": round(100 * freq[v], 3)})
        print(f"  {col}: {len(counts)} categories, {len(rare)} rare "
              f"({int(rare.sum())} rows, {100 * rare.sum() / max(counts.sum(), 1):.2f}%)")
        if len(rare):
            shown = ", ".join(f"{v!r} ({c})" for v, c in rare.head(20).items())
            print(f"    rare: {shown}{' ...' if len(rare) > 20 else ''}")

        if action == "group" and len(rare) and (len(rare) > 1 or group_single):
            s[s.isin(rare.index)] = other_label
            out[col] = s
            print(f"    grouped into {other_label!r}: unique {len(counts)} -> "
                  f"{out[col].nunique(dropna=True)}")
        elif action == "group" and len(rare) == 1:
            print("    only one rare category — not grouped (set group_single=True to force)")
    return out, pd.DataFrame(rows, columns=["column", "category", "count", "frequency_%"])
