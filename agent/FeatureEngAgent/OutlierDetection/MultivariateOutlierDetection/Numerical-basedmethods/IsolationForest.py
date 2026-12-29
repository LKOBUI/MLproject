"""
Isolation Forest (Outliear.txt, multivariate numerical method) — sklearn.ensemble.IsolationForest. Rule: predict == -1 (configured contamination).

Already implemented in OutliearOnRegressorVarible/RegressorOutlierDetection.py, so it is
imported from there and not written again.
Usage: IsolationForestDetection(df, contamination="auto", n_estimators=200, random_state=0) -> {"outliers": [rows], "anomaly_score": Series}
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "OutliearOnRegressorVarible"))
from RegressorOutlierDetection import IsolationForestDetection  # noqa: E402,F401
