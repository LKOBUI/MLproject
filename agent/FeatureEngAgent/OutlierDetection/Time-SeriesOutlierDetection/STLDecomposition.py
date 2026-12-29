"""
STL Decomposition (Outliear.txt, time-series method 2) — statsmodels.tsa.seasonal.STL.

Splits the series into trend + seasonal + remainder with LOESS (robust=True so outliers do
not distort trend and season). Score = robust z of the remainder. Rule: |z| > threshold.
`period` = length of one season (e.g. 12 for monthly data); may be omitted only when the
series has a DatetimeIndex with a frequency.
"""
import os
import sys

from statsmodels.tsa.seasonal import STL

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _timeseries_common import prepare_series, report, robust_z  # noqa: E402


def STLDecomposition(data, column=None, time_column=None, period=None, robust=True, threshold=3.0):
    """Returns dict: outliers [rows], trend, seasonal, resid, score (robust z), records."""
    s = prepare_series(data, column, time_column)
    try:
        res = STL(s, period=period, robust=robust).fit()
    except ValueError as e:
        raise ValueError(f"STL failed ({e}). Give `period` (season length).") from e
    z = robust_z(res.resid)
    idx, records = report("STL Decomposition", f"|robust z of remainder| > {threshold} (period={period})",
                          s, z.abs() > threshold, z)
    return {"outliers": idx, "trend": res.trend, "seasonal": res.seasonal, "resid": res.resid,
            "score": z, "records": records}
