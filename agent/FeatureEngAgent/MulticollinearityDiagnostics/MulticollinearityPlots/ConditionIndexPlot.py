"""
Condition Index Plot — identify near-linear dependencies among regressors.

One bar per dimension (eigenvalue of the correlation matrix), with the limits of
rules/thresholds.json:
    condition index > 10 (CONDITION_NUMBER_MODERATE)  moderate concern
    condition index > 30 (CONDITION_NUMBER_HIGH)      serious concern
The largest condition index is the condition number. A dimension above the first limit also names
the regressors that form the dependency (|eigenvector loading| >= loading_cutoff).
The values come from EigenvalueBasedDiagnostics.py (standardized regressors).

Usage: ConditionIndexPlot(endog, exog, save_path="condition_index_plot.png")
       -> {"path", "condition_index": DataFrame, "involved": {dimension: [regressors]}}
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _plot_common import prepare, save, threshold_bars  # noqa: E402
from EigenvalueBasedDiagnostics import EigenvalueBasedDiagnostics  # noqa: E402


def ConditionIndexPlot(endog, exog, moderate=10, high=30, loading_cutoff=0.3,
                       save_path="condition_index_plot.png", show=False):
    """
    Parameters
    ----------
    endog : array-like or None   target; only used to drop rows where it is missing
    exog : DataFrame             numeric regressors, no constant (encode categoricals first)
    moderate, high : float       limits (thresholds.json CONDITION_NUMBER_MODERATE, _HIGH)
    loading_cutoff : float       a regressor is named when its |loading| is at least this
    save_path : str or None      PNG file

    Returns dict: path, condition_index (DataFrame), involved ({dimension: [regressors]})
    """
    y, X = prepare(endog, exog)
    eig, _ = EigenvalueBasedDiagnostics(y, X)
    involved = {}
    for _, row in eig[eig["Condition Index"] > moderate].iterrows():
        load = {c: abs(row[f"vec_{c}"]) for c in X.columns}
        involved[int(row["Dimension"])] = [c for c in sorted(load, key=load.get, reverse=True)
                                           if load[c] >= loading_cutoff]
    # Printed in full; the plot names at most four, so the labels stay readable.
    for dim, names in involved.items():
        print(f"Dimension {dim}: dependency between {names}")
    notes = []
    for d in eig["Dimension"]:
        names = [str(c) for c in involved.get(int(d), [])]
        notes.append(", ".join(names[:4]) + (f" +{len(names) - 4} more" if len(names) > 4 else ""))
    labels = [f"Dim {d} (λ = {max(v, 0):.2g})" for d, v in zip(eig["Dimension"], eig["Eigenvalue"])]
    fig = threshold_bars(labels, eig["Condition Index"], notes,
                         {moderate: "moderate", high: "serious"},
                         "Condition index", "Condition index by dimension")
    return {"path": save(fig, save_path, show), "condition_index": eig, "involved": involved}
