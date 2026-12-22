"""
Typographical correction (fuzzy matching)

Fixes misspellings such as "Mumbay" -> "Mumbai", "Femal" -> "Female".

Two modes:
  - valid_categories given : each label is mapped to the most similar valid
                             category if similarity >= threshold
  - no valid list          : frequency-based; a less frequent label is merged into a
                             MORE frequent similar label (the frequent one is assumed correct)

Similarity is 0..1 (rapidfuzz ratio if installed, otherwise difflib.SequenceMatcher),
compared on lower-cased, stripped text. Run LabelInconsistencyCorrection first.
"""

import difflib

import pandas as pd

from common import as_object, categorical_columns, print_mapping

try:
    from rapidfuzz import fuzz

    def similarity(a, b):
        return fuzz.ratio(a, b) / 100.0
    BACKEND = "rapidfuzz"
except ImportError:
    def similarity(a, b):
        return difflib.SequenceMatcher(None, a, b).ratio()
    BACKEND = "difflib"


def _k(v):
    return str(v).strip().lower()


def TypographicalCorrection(df, columns=None, valid_categories=None, threshold=0.8,
                            min_ratio=2.0, protect=None):
    """
    Parameters
    ----------
    valid_categories : dict or None  {column: [correct spellings]}
    threshold : float  minimum similarity (0..1) to correct a label
    min_ratio : float  frequency mode only: the target must be at least this many
                times more frequent than the label being corrected
    protect : dict or None  {column: [labels never to change]}

    Returns (cleaned DataFrame copy, report DataFrame of corrections)
    """
    out = df.copy()
    rows = []
    print(f"\n=== Typographical Correction (backend={BACKEND}, threshold={threshold}) ===")
    for col in categorical_columns(df, columns):
        s = as_object(out[col])
        counts = s.value_counts(dropna=True)
        keep = set((protect or {}).get(col, []))
        mapping = {v: v for v in counts.index}

        if valid_categories and col in valid_categories:
            valid = list(valid_categories[col])
            for v in counts.index:
                if v in valid or v in keep:
                    continue
                scores = [(similarity(_k(v), _k(c)), c) for c in valid]
                score, best = max(scores)
                if score >= threshold:
                    mapping[v] = best
                    rows.append({"column": col, "original": v, "corrected": best,
                                 "similarity": round(score, 3), "rows": int(counts[v]),
                                 "mode": "valid list"})
        else:
            labels = list(counts.index)                       # most frequent first
            for i, v in enumerate(labels):
                if v in keep:
                    continue
                best, best_score = None, 0.0
                for t in labels[:i]:                          # only more frequent labels
                    if mapping[t] != t:
                        continue                              # target itself was corrected
                    if counts[t] < min_ratio * counts[v]:
                        continue
                    sc = similarity(_k(v), _k(t))
                    if sc >= threshold and sc > best_score:
                        best, best_score = t, sc
                if best is not None:
                    mapping[v] = best
                    rows.append({"column": col, "original": v, "corrected": best,
                                 "similarity": round(best_score, 3), "rows": int(counts[v]),
                                 "mode": "frequency"})

        out[col] = s.map(lambda x: mapping.get(x, x) if pd.notna(x) else x)
        print_mapping(col, mapping, counts.to_dict())
    report = pd.DataFrame(rows, columns=["column", "original", "corrected", "similarity",
                                         "rows", "mode"])
    print("Review the corrections: short labels (e.g. 'Mr'/'Ms') can look similar but differ.")
    return out, report
