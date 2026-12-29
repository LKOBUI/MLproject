"""
Rolling Z-Score (Outliear.txt, time-series method 6) — custom implementation.

z_t = (x_t - mean of the previous `window` values) / std of the previous `window` values.
Only past values are used (the window is shifted by one), so a spike does not hide itself.
Rule: |z| > threshold (default 3). The first `min_periods` points are not tested.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _timeseries_common import prepare_series, report  # noqa: E402


def RollingZScore(data, column=None, time_column=None, window=20, min_periods=None, threshold=3.0):
    """Returns dict: outliers [rows], rolling_mean, rolling_std, score (z), records."""
    s = prepare_series(data, column, time_column)
    mp = min_periods or max(3, window // 2)
    past = s.shift(1).rolling(window, min_periods=mp)
    mean, std = past.mean(), past.std()
    z = (s - mean) / std.replace(0, np.nan)
    idx, records = report("Rolling Z-Score", f"|z| > {threshold} (past window={window})",
                          s, z.abs() > threshold, z)
    return {"outliers": idx, "rolling_mean": mean, "rolling_std": std, "score": z, "records": records}
