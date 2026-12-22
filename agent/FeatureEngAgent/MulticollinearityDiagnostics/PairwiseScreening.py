"""
C1. Pairwise screening
Correlation matrix + heatmap, and flag pairs with |r| above a threshold (0.8-0.9).
Note: pairwise screening misses multicollinearity involving 3+ variables;
use VIF / eigenvalue diagnostics as well.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def Correlations(exog, method="pearson", threshold=0.8, severe_threshold=0.9,
                 save_path="correlation_heatmap.png", show=True):
    """
    Parameters
    ----------
    exog : DataFrame
        Predictors (only numeric columns are used).
    method : 'pearson' | 'spearman' | 'kendall'
    threshold : float
        |r| above this is flagged as 'High'.
    severe_threshold : float
        |r| above this is flagged as 'Severe'.
    save_path : str or None
        Where to save the heatmap image.

    Returns
    -------
    corr : DataFrame          correlation matrix
    flagged : DataFrame       pairs with |r| > threshold
    """
    X = pd.DataFrame(exog).select_dtypes("number").dropna()
    corr = X.corr(method=method)

    print(f"\n=== Correlation Matrix ({method}) ===")
    print(corr.round(3).to_string())

    # Heatmap
    p = len(corr)
    fig, ax = plt.subplots(figsize=(max(6, 0.8 * p + 2), max(5, 0.7 * p + 1)))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(p))
    ax.set_yticks(range(p))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    for i in range(p):
        for j in range(p):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.6 else "black")
    fig.colorbar(im, ax=ax, label="r")
    ax.set_title(f"Correlation Heatmap ({method})")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"\nHeatmap saved to: {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)

    # Flag pairs (upper triangle only)
    rows = []
    cols = corr.columns
    for i in range(p):
        for j in range(i + 1, p):
            r = corr.iloc[i, j]
            if abs(r) > threshold:
                rows.append({"Feature 1": cols[i], "Feature 2": cols[j], "r": round(r, 4),
                             "|r|": round(abs(r), 4),
                             "Flag": "Severe" if abs(r) > severe_threshold else "High"})
    flagged = pd.DataFrame(rows, columns=["Feature 1", "Feature 2", "r", "|r|", "Flag"])
    if not flagged.empty:
        flagged = flagged.sort_values("|r|", ascending=False).reset_index(drop=True)

    print(f"\n=== Flagged pairs (|r| > {threshold}; Severe if > {severe_threshold}) ===")
    print(flagged.to_string(index=False) if not flagged.empty else "No pairs flagged.")
    return corr, flagged
