"""
Seasonal Decomposition (Outliear.txt, time-series method 3) — statsmodels.tsa.seasonal.seasonal_decompose().

Classical decomposition with moving averages: model="additive" (x = T + S + R) or
"multiplicative" (x = T · S · R, positive data only). Score = robust z of the residual
(for multiplicative, of residual - 1). Rule: |z| > threshold.
The first and last period//2 residuals are NaN (centred moving average) and are not tested.
"""
import os
import sys

from statsmodels.tsa.seasonal import seasonal_decompose

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _timeseries_common import prepare_series, report, robust_z  # noqa: E402


def SeasonalDecomposition(data, column=None, time_column=None, period=None, model="additive",
                          threshold=3.0):
    """Returns dict: outliers [rows], trend, seasonal, resid, score (robust z), records."""
    s = prepare_series(data, column, time_column)
    res = seasonal_decompose(s, model=model, period=period)
    resid = res.resid if model == "additive" else res.resid - 1
    z = robust_z(resid)
    n_nan = int(resid.isna().sum())
    if n_nan:
        print(f"{n_nan} edge residuals are NaN (moving-average edges) and are not tested.")
    idx, records = report("Seasonal Decomposition", f"|robust z of residual| > {threshold} ({model})",
                          s, z.abs() > threshold, z)
    return {"outliers": idx, "trend": res.trend, "seasonal": res.seasonal, "resid": res.resid,
            "score": z, "records": records}
