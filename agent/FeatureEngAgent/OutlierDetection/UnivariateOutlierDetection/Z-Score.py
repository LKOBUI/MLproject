"""
Z-Score (Outliear.txt, univariate method 1) — scipy.stats.zscore(). Rule: |Z| > 3.

Already implemented in OutliearOnRegressorVarible/RegressorOutlierDetection.py, so it is
imported from there and not written again.
Usage: ZScore(df, threshold=3.0) -> {"outliers": {column: [rows]}, "scores": DataFrame}
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "OutliearOnRegressorVarible"))
from RegressorOutlierDetection import ZScore  # noqa: E402,F401
