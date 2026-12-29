"""
IQR Method (Outliear.txt, univariate method 3). Rule: x < Q1 - 1.5·IQR or x > Q3 + 1.5·IQR.

Already implemented in OutliearOnRegressorVarible/RegressorOutlierDetection.py, so it is
imported from there and not written again.
Usage: IQR(df, k=1.5) -> {"outliers": {column: [rows]}, "bounds": DataFrame}
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "OutliearOnRegressorVarible"))
from RegressorOutlierDetection import IQR  # noqa: E402,F401
