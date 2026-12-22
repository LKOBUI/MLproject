"""
Category consolidation

Merges categories that mean the same thing (synonyms, abbreviations, sub-categories)
into one label, using a user mapping in either form:

  value mapping : {"gender": {"M": "Male", "Man": "Male", "F": "Female"}}
  group mapping : {"gender": {"Male": ["M", "Man", "Boy"], "Female": ["F", "Woman"]}}

Matching is case-insensitive and ignores surrounding whitespace by default.
"""

import pandas as pd

from common import as_object, print_mapping


def _to_value_map(m):
    """Accept {old: new} or {new: [old, ...]} and return {old: new}."""
    out = {}
    for k, v in m.items():
        if isinstance(v, (list, tuple, set)):
            for old in v:
                out[old] = k
        else:
            out[k] = v
    return out


def CategoryConsolidation(df, mapping, case_insensitive=True, unmapped=None):
    """
    Parameters
    ----------
    mapping : dict  {column: {old: new}} or {column: {new: [old, ...]}}
    case_insensitive : match labels ignoring case and surrounding spaces
    unmapped : None or str  None keeps unmapped labels as they are; a string
               (e.g. "Other") replaces every label not in the mapping

    Returns (cleaned DataFrame copy, applied mappings {column: {original: new}})
    """
    out = df.copy()
    applied = {}
    print("\n=== Category Consolidation ===")
    for col, m in mapping.items():
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found")
        vmap = _to_value_map(m)
        targets = set(vmap.values())
        norm = (lambda x: str(x).strip().lower()) if case_insensitive else (lambda x: x)
        lookup = {norm(k): v for k, v in vmap.items()}

        s = as_object(out[col])
        counts = s.value_counts(dropna=True)
        col_map = {}
        for v in counts.index:
            if norm(v) in lookup:
                col_map[v] = lookup[norm(v)]
            elif v in targets or unmapped is None:
                col_map[v] = v
            else:
                col_map[v] = unmapped
        out[col] = s.map(lambda x: col_map.get(x, x) if pd.notna(x) else x)
        applied[col] = col_map
        print_mapping(col, col_map, counts.to_dict())
        print(f"    unique labels: {counts.size} -> {out[col].nunique(dropna=True)}")
    return out, applied
