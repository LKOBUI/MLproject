"""
VIF Bar Plot — compare multicollinearity levels across regressors.

One bar per regressor, highest VIF first, with the limits of rules/thresholds.json:
    VIF > 5  (VIF_MODERATE)  potential multicollinearity
    VIF > 10 (VIF_HIGH)      serious multicollinearity concern
The VIF values come from VIF.py (vif_factor); nothing is calculated again here.

Usage: VIFBarPlot(endog, exog, save_path="vif_bar_plot.png") -> {"path", "vif": DataFrame}
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _plot_common import prepare, save, threshold_bars  # noqa: E402
from VIF import vif_factor  # noqa: E402


def VIFBarPlot(endog, exog, moderate=5, high=10, save_path="vif_bar_plot.png", show=False):
    """
    Parameters
    ----------
    endog : array-like or None   target; only used to drop rows where it is missing
    exog : DataFrame             numeric regressors, no constant (encode categoricals first)
    moderate, high : float       VIF limits (thresholds.json VIF_MODERATE, VIF_HIGH)
    save_path : str or None      PNG file

    Returns dict: path, vif (DataFrame: Feature, VIF, Tolerance, Interpretation)
    """
    y, X = prepare(endog, exog)
    vif, _ = vif_factor(y, X)
    fig = threshold_bars(vif["Feature"], vif["VIF"], [""] * len(vif),
                         {moderate: "potential", high: "serious"},
                         "Variance Inflation Factor", "VIF by regressor")
    return {"path": save(fig, save_path, show), "vif": vif}
