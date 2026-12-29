"""
ARIMA Residual Analysis (Outliear.txt, time-series method 4) — statsmodels.tsa.arima.model.ARIMA.

Fit ARIMA(order) and standardize the one-step residuals: z = e_t / sqrt(sigma²).
Rule: |z| > threshold (default 3). The first d + p residuals depend on start-up values
and are not tested.
"""
import os
import sys

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _timeseries_common import prepare_series, report  # noqa: E402


def ARIMAResidualAnalysis(data, column=None, time_column=None, order=(1, 0, 0), threshold=3.0):
    """Returns dict: outliers [rows], resid, score (standardized residual), results, records."""
    s = prepare_series(data, column, time_column)
    res = ARIMA(s.reset_index(drop=True), order=order).fit()
    resid = pd.Series(np.asarray(res.resid), index=s.index)
    z = resid / np.sqrt(res.params["sigma2"])
    burn = order[1] + order[0]
    if burn:
        z.iloc[:burn] = np.nan
    print(f"ARIMA{order}: AIC = {res.aic:.2f}; first {burn} residual(s) not tested")
    idx, records = report("ARIMA Residual Analysis", f"|e_t / sigma| > {threshold} (order={order})",
                          s, z.abs() > threshold, z)
    return {"outliers": idx, "resid": resid, "score": z, "results": res, "records": records}
