"""
Mahalanobis Distance (Outliear.txt, multivariate numerical method) — scipy.spatial.distance.mahalanobis(). Rule: D² > χ²(p, 0.975), p = number of variables.

Already implemented in OutliearOnRegressorVarible/RegressorOutlierDetection.py, so it is
imported from there and not written again.
Usage: MahalanobisDistance(df, alpha=0.025) -> {"outliers": [rows], "distance": Series, "cutoff_D2": float}
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "OutliearOnRegressorVarible"))
from RegressorOutlierDetection import MahalanobisDistance  # noqa: E402,F401
