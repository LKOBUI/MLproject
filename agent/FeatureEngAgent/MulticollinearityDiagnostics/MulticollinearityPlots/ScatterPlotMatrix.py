"""
Scatter Plot Matrix — visually examine pairwise relationships between regressors.

    lower triangle   scatter plot of each pair
    diagonal         histogram of each regressor
    upper triangle   Pearson r; bold on a shaded cell when |r| > 0.8 (thresholds.json CORR_HIGH)

r uses every complete row. With more than `max_points` rows the scatter plots show a random
sample, and the title says so.

Usage: ScatterPlotMatrix(exog, save_path="scatter_plot_matrix.png") -> {"path", "correlation", ...}
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _plot_common import (BAR_COLOR, GRID_COLOR, TEXT_PRIMARY, TEXT_SECONDARY,  # noqa: E402
                          plt, prepare, save)


def ScatterPlotMatrix(exog, columns=None, threshold=0.8, max_points=2000, random_state=42,
                      save_path="scatter_plot_matrix.png", show=False):
    """
    Parameters
    ----------
    exog : DataFrame             numeric regressors
    columns : list or None       draw only these (useful above about 10 regressors)
    threshold : float            |r| above this is highlighted
    max_points : int             most rows drawn per scatter plot
    save_path : str or None      PNG file

    Returns dict: path, correlation (DataFrame), high_pairs [[a, b, r]], n_rows, n_drawn
    """
    _, X = prepare(None, exog if columns is None else exog[list(columns)])
    p = X.shape[1]
    if p > 12:
        print(f"{p} regressors: the panels are small. Use columns=[...] to draw fewer.")
    corr = X.corr()
    shown = X.sample(max_points, random_state=random_state) if len(X) > max_points else X

    size = min(2.0 * p, 40)
    fig, axes = plt.subplots(p, p, figsize=(size, size), squeeze=False)
    for i, row in enumerate(X.columns):
        for j, col in enumerate(X.columns):
            ax = axes[i, j]
            if i > j:
                ax.scatter(shown[col], shown[row], s=8, alpha=0.4, color=BAR_COLOR, linewidths=0)
            elif i == j:
                ax.hist(X[col], bins=20, color=BAR_COLOR, edgecolor="white", linewidth=0.6)
            else:
                r = corr.iloc[i, j]
                strong = abs(r) > threshold
                ax.text(0.5, 0.5, f"{r:.2f}", transform=ax.transAxes, ha="center", va="center",
                        fontsize=13, color=TEXT_PRIMARY if strong else TEXT_SECONDARY,
                        fontweight="bold" if strong else "normal")
                if strong:
                    ax.set_facecolor("#d3e5fa")
            ax.tick_params(labelsize=7, colors=TEXT_SECONDARY, length=2)
            ax.locator_params(nbins=3)
            for side in ax.spines.values():
                side.set_color(GRID_COLOR)
            if i < p - 1 or i < j:
                ax.set_xticklabels([])
            if j > 0 or i == 0:                     # the first histogram's counts are not the row's scale
                ax.set_yticklabels([])
            if i < j:
                ax.set_xticks([])
                ax.set_yticks([])
            if i == p - 1:
                ax.set_xlabel(col, fontsize=9, color=TEXT_PRIMARY)
            if j == 0:
                ax.set_ylabel(row, fontsize=9, color=TEXT_PRIMARY)
    drawn = f"{len(shown)} of {len(X)} rows drawn" if len(shown) < len(X) else f"{len(X)} rows"
    fig.suptitle(f"Scatter plot matrix ({drawn}; shaded: |r| > {threshold:g})", color=TEXT_PRIMARY)
    fig.tight_layout(h_pad=0.3, w_pad=0.3)

    cols = list(X.columns)
    pairs = [[cols[i], cols[j], round(float(corr.iloc[i, j]), 4)]
             for i in range(p) for j in range(i + 1, p) if abs(corr.iloc[i, j]) > threshold]
    return {"path": save(fig, save_path, show), "correlation": corr, "high_pairs": pairs,
            "n_rows": len(X), "n_drawn": len(shown)}
