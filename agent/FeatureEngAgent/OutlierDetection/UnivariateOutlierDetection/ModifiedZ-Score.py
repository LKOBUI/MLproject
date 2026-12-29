"""
Modified Z-Score (Outliear.txt, univariate method 2) — median + MAD.
Rule: |0.6745 (x - median) / MAD| > 3.5.

Already implemented in OutliearOnRegressorVarible/RegressorOutlierDetection.py, so it is
imported from there and not written again.
Usage: ModifiedZScore(df, threshold=3.5) -> {"outliers": {column: [rows]}, "scores": DataFrame}
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "OutliearOnRegressorVarible"))
from RegressorOutlierDetection import ModifiedZScore  # noqa: E402,F401
