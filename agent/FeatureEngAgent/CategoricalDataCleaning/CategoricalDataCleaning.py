"""
Categorical data cleaning pipeline

Runs the methods in a sensible order (each step can be switched off):
  1. Unknown category handling       placeholder tokens -> 'Unknown' (before
                                     normalizing, so '-' / '?' are still recognisable)
  2. Label inconsistency correction  case / whitespace / separators / unicode
  3. Typographical correction        fuzzy-match misspellings
  4. Category consolidation          user synonym mapping
  5. Rare category detection         flag or group rare labels into 'Other'

Each step is also available on its own:
  from UnknownCategoryHandling import UnknownCategoryHandling
  from LabelInconsistencyCorrection import LabelInconsistencyCorrection
  from TypographicalCorrection import TypographicalCorrection
  from CategoryConsolidation import CategoryConsolidation
  from RareCategoryDetection import RareCategoryDetection
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from CategoryConsolidation import CategoryConsolidation  # noqa: E402
from common import categorical_columns  # noqa: E402
from LabelInconsistencyCorrection import LabelInconsistencyCorrection  # noqa: E402
from RareCategoryDetection import RareCategoryDetection  # noqa: E402
from TypographicalCorrection import TypographicalCorrection  # noqa: E402
from UnknownCategoryHandling import UnknownCategoryHandling  # noqa: E402


def CategoricalDataCleaning(df, columns=None,
                            unknown=True, unknown_kwargs=None,
                            label=True, label_kwargs=None,
                            typo=True, typo_kwargs=None,
                            consolidation_mapping=None, consolidation_kwargs=None,
                            rare=True, rare_kwargs=None):
    """
    Parameters
    ----------
    df : DataFrame
    columns : list or None (None = all object/category/string columns)
    <step>         : True/False to run the step
    <step>_kwargs  : dict of extra arguments for that step, e.g.
                     unknown_kwargs={"strategy": "nan"}
                     label_kwargs={"case": "lower"}
                     typo_kwargs={"threshold": 0.9, "valid_categories": {...}}
                     rare_kwargs={"min_freq": 0.02, "action": "group"}
    consolidation_mapping : dict for CategoryConsolidation (step skipped if None)

    Returns (cleaned DataFrame copy, reports dict)
    """
    cols = categorical_columns(df, columns)
    print(f"Categorical columns: {cols}")
    before = {c: df[c].nunique(dropna=True) for c in cols}
    out, reports = df.copy(), {}

    if unknown:
        out, reports["unknown"] = UnknownCategoryHandling(out, cols, **(unknown_kwargs or {}))
    if label:
        out, reports["label"] = LabelInconsistencyCorrection(out, cols, **(label_kwargs or {}))
    if typo:
        out, reports["typo"] = TypographicalCorrection(out, cols, **(typo_kwargs or {}))
    if consolidation_mapping:
        out, reports["consolidation"] = CategoryConsolidation(out, consolidation_mapping,
                                                              **(consolidation_kwargs or {}))
    if rare:
        out, reports["rare"] = RareCategoryDetection(out, cols, **(rare_kwargs or {}))

    print("\n=== Summary: unique categories per column ===")
    for c in cols:
        print(f"  {c}: {before[c]} -> {out[c].nunique(dropna=True)}")
    return out, reports
