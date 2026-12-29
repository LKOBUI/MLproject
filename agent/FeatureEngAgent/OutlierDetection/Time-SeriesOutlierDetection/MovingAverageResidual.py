"""
Moving Average Residual (Outliear.txt, time-series method 1) — pandas rolling().

residual = x - centred moving average (window `window`); score = robust z of the residuals.
Rule: |z| > threshold (default 3). The first and last window//2 points have a shorter window
(min_periods=1).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _timeseries_common import prepare_series, report, robust_z  # noqa: E402


def MovingAverageResidual(data, column=None, time_column=None, window=7, threshold=3.0):
    """Returns dict: outliers [rows], moving_average, residual, score (robust z), records."""
    s = prepare_series(data, column, time_column)
    ma = s.rolling(window, center=True, min_periods=1).mean()
    resid = s - ma
    z = robust_z(resid)
    idx, records = report("Moving Average Residual", f"|robust z of residual| > {threshold} (window={window})",
                          s, z.abs() > threshold, z)
    return {"outliers": idx, "moving_average": ma, "residual": resid, "score": z, "records": records}
