"""Shared helpers for the multicollinearity plots (input checks, bar chart style, saving)."""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# The diagnostics tools (VIF.py, EigenvalueBasedDiagnostics.py) are one folder up.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

BAR_COLOR = "#257de0"            # same blue as the other plots of this project
TEXT_PRIMARY, TEXT_SECONDARY = "#191919", "#666666"
GRID_COLOR, LINE_COLOR = "#e6e6e6", "#8a8a8a"
DISPLAY_CAP = 1e6                # larger values are drawn at this length and labelled "> 1e6"


def prepare(endog, exog):
    """
    (endog, X): the numeric, non-constant regressors on complete rows (rows with a missing target
    are dropped too). endog may be None: these measures depend on the regressors only.
    """
    X = pd.DataFrame(exog)
    numeric = X.select_dtypes("number")
    skipped = [c for c in X.columns if c not in numeric.columns]
    if skipped:
        print(f"Skipped (not numeric, encode them first): {skipped}")
    if endog is not None:
        numeric = numeric[pd.Series(np.asarray(endog).ravel(), index=X.index).notna()]
    numeric = numeric.dropna()
    constant = [c for c in numeric.columns if numeric[c].nunique() < 2]
    if constant:
        print(f"Skipped (constant): {constant}")
        numeric = numeric.drop(columns=constant)
    if numeric.shape[1] < 2 or len(numeric) < 3:
        raise ValueError(f"Need at least 2 numeric, non-constant regressors and 3 complete rows; got "
                         f"{numeric.shape[1]} regressor(s) and {len(numeric)} row(s).")
    return np.zeros(len(numeric)), numeric


def threshold_bars(labels, values, notes, limits, xlabel, title):
    """
    Horizontal bars starting at 1 (the lowest possible value of a VIF and of a condition index),
    with one dashed line per limit {value: meaning}. The axis is logarithmic above 100.
    """
    values = np.asarray(values, dtype=float)
    drawn = np.where(np.isfinite(values), np.minimum(values, DISPLAY_CAP), DISPLAY_CAP)
    top = max(drawn.max(), max(limits))
    fig, ax = plt.subplots(figsize=(9, max(3.2, 0.42 * len(labels) + 1.8)))
    y = np.arange(len(labels))
    ax.barh(y, drawn - 1, left=1, height=0.62, color=BAR_COLOR, zorder=2)
    if top > 100:
        ax.set_xscale("log")
        ax.set_xlim(1, top ** 1.35)
        xlabel += " (log scale)"
    else:
        ax.set_xlim(1, 1 + (top - 1) * 1.3)
    for k, (limit, meaning) in enumerate(limits.items()):
        left = k == 0 and len(limits) > 1               # either side of the lines, so labels never meet
        ax.axvline(limit, color=LINE_COLOR, lw=1.2, ls="--", zorder=3)
        ax.annotate(f"> {limit:g}\n{meaning}", (limit, 1), xycoords=("data", "axes fraction"),
                    xytext=(-3 if left else 3, 4), textcoords="offset points",
                    ha="right" if left else "left", fontsize=8, color=TEXT_SECONDARY)
    for i, (value, end, note) in enumerate(zip(values, drawn, notes)):
        text = f"{value:.1f}" if value <= DISPLAY_CAP else "> 1e6 (perfect dependency)"
        ax.annotate(text + (f"  {note}" if note else ""), (end, i), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT_PRIMARY, zorder=4,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_yticks(y, [str(v) for v in labels], color=TEXT_PRIMARY)
    ax.invert_yaxis()                                   # first label on top
    ax.set_xlabel(xlabel, color=TEXT_SECONDARY)
    ax.set_title(title, color=TEXT_PRIMARY, pad=34, loc="left")
    ax.tick_params(axis="x", colors=TEXT_SECONDARY)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID_COLOR, lw=0.8, zorder=0)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    return fig


def save(fig, save_path, show):
    """Save the figure (its folder is created), show or close it, and return the path."""
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=120, bbox_inches="tight", facecolor="white")
        print(f"Plot saved to: {save_path}")
    if show:
        plt.show()
    plt.close(fig)
    return save_path
