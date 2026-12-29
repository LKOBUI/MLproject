"""
Local Outlier Factor (LOF) (Outliear.txt, multivariate numerical method) — sklearn.neighbors.LocalOutlierFactor on standardized data. Rule: fit_predict == -1.

Already implemented in OutliearOnRegressorVarible/RegressorOutlierDetection.py, so it is
imported from there and not written again.
Usage: LocalOutlierFactorDetection(df, n_neighbors=20, contamination="auto") -> {"outliers": [rows], "lof": Series}
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "OutliearOnRegressorVarible"))
from RegressorOutlierDetection import LocalOutlierFactorDetection  # noqa: E402,F401
