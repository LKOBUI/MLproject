"""
Residuals vs Each Regressor
===========================
Objective: plots to identify nonlinear relationships, heteroscedasticity, unusual residual
patterns and potential model misspecification for each independent variable.

| Step | What is done                                              | Library / function             |
|------|-----------------------------------------------------------|--------------------------------|
| 1    | Fit multiple linear regression of y on all regressors X   | statsmodels OLS (fit_ols)      |
| 2    | Predicted values  ŷ                                       | results.fittedvalues           |
| 3    | Residuals  e_i = y_i − ŷ_i                                | y − ŷ                          |
| 4    | Take each regressor X_j from the original feature matrix  | pandas                         |
| 5    | Scatter plot: X_j on the x-axis, residuals on the y-axis  | matplotlib                     |
| 6    | Horizontal reference line at residual = 0                 | matplotlib axhline             |

Steps 7–11 (reading the plots: random scatter, curves, funnels, clusters, extreme residuals)
are done by the user from the saved plots.

Only numerical continuous variables are used for X and y: numeric (not boolean) with more
than `min_unique` distinct values. Other columns are excluded and listed with the reason.
The target must be continuous, otherwise an error is raised.
OLS models only: the OLS warning from ResidualAnalysis/ols_base.py is always shown.
"""

import os
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "ResidualAnalysis"))
from ols_base import fit_ols  # noqa: E402


# ---------------------------------------------------------------------- #
# Helpers
# ---------------------------------------------------------------------- #
def _why_not_continuous(s, min_unique):
    """Return None if the column is numerical continuous, else the reason it is not."""
    if s.dtype == bool or pd.api.types.is_bool_dtype(s):
        return "boolean"
    if not pd.api.types.is_numeric_dtype(s):
        return f"non-numeric ({s.dtype})"
    n_unique = int(s.nunique(dropna=True))
    if n_unique <= min_unique:
        return f"only {n_unique} unique values (categorical/discrete code)"
    return None


def _save(fig, out_dir, name, show):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return path


def _safe_name(col):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(col)).strip("_") or "column"


def _scatter(ax, x, e, col):
    ax.scatter(x, e, s=18, alpha=0.6, color="steelblue", edgecolor="white", linewidth=0.4)
    ax.axhline(0, color="red", linestyle="--", linewidth=1.2)
    ax.set_xlabel(str(col))
    ax.set_ylabel("Residual  e = y − ŷ")
    ax.set_title(f"Residuals vs {col}")
    ax.grid(alpha=0.3)


# ---------------------------------------------------------------------- #
# API
# ---------------------------------------------------------------------- #
def ResidualsVsRegressor(df, target, regressors=None, min_unique=10,
                         out_dir="residuals_vs_regressor_plots", show=False, ncols=3):
    """
    Parameters
    ----------
    df : DataFrame with the target and the regressors.
    target : name of the target column (must be numerical continuous).
    regressors : list of regressor columns; default = every other column.
                 Columns that are not numerical continuous are excluded.
    min_unique : a column needs more than this many distinct values to count as continuous.
    out_dir : folder for the plots.
    show : also display the plots.
    ncols : columns in the combined grid plot.

    Returns
    -------
    dict:
        results    : fitted statsmodels OLS results
        data       : DataFrame with y, y_hat, residual and every regressor used (rows used)
        regressors : regressor columns used
        excluded   : {column: reason} for columns left out
        plots      : {regressor: path} plus "all" for the combined grid
    """
    if target not in df.columns:
        raise KeyError(f"Target '{target}' not found in the DataFrame.")
    reason = _why_not_continuous(df[target], min_unique)
    if reason is not None:
        raise TypeError(f"Target '{target}' is not numerical continuous ({reason}). "
                        "Residuals vs regressor plots need a continuous target and OLS.")

    candidates = [c for c in (regressors if regressors is not None else df.columns)
                  if c != target]
    missing = [c for c in candidates if c not in df.columns]
    if missing:
        raise KeyError(f"Regressors not found in the DataFrame: {missing}")
    excluded = {c: r for c in candidates
                if (r := _why_not_continuous(df[c], min_unique)) is not None}
    used = [c for c in candidates if c not in excluded]

    print("\n=== Residuals vs Each Regressor ===")
    print(f"Target (y): {target}")
    print(f"Regressors used (X): {used}")
    if excluded:
        print("Excluded (not numerical continuous):")
        for c, r in excluded.items():
            print(f"  {c}: {r}")
    if not used:
        raise ValueError("No numerical continuous regressors left to fit the model.")

    # 1. Fit multiple linear regression (rows with missing values are dropped)
    fit = fit_ols(df[target], df[used])
    res = fit["results"]
    index = fit["index"]
    print(f"\nStep 1: OLS fitted on {fit['n']} rows, {len(used)} regressors "
          f"(R² = {res.rsquared:.4f}, adj. R² = {res.rsquared_adj:.4f})")

    # 2. Predicted values
    y = pd.Series(np.asarray(res.model.endog, dtype=float), index=index, name=target)
    y_hat = pd.Series(np.asarray(res.fittedvalues, dtype=float), index=index, name="y_hat")
    print("Step 2: predicted values ŷ calculated")

    # 3. Residuals e_i = y_i - ŷ_i
    resid = (y - y_hat).rename("residual")
    print(f"Step 3: residuals calculated (mean = {resid.mean():.3g}, std = {resid.std():.4g}, "
          f"min = {resid.min():.4g}, max = {resid.max():.4g})")

    # 4. Each regressor from the original feature matrix (same rows as the model)
    X = df.loc[index, used].astype(float)
    data = pd.concat([y, y_hat, resid, X], axis=1)
    print(f"Step 4: {len(used)} regressor(s) extracted")

    # 5-6. One scatter plot per regressor with a zero line, plus a combined grid
    plots = {}
    for col in used:
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        _scatter(ax, X[col], resid, col)
        plots[col] = _save(fig, out_dir, f"residuals_vs_{_safe_name(col)}.png", show)

    nrows = int(np.ceil(len(used) / ncols))
    fig, axes = plt.subplots(nrows, min(ncols, len(used)),
                             figsize=(5.5 * min(ncols, len(used)), 4.2 * nrows), squeeze=False)
    axes = axes.flatten()
    for ax, col in zip(axes, used):
        _scatter(ax, X[col], resid, col)
    for ax in axes[len(used):]:
        ax.set_visible(False)
    fig.suptitle(f"Residuals vs each regressor (OLS, y = {target})", fontsize=13)
    fig.tight_layout()
    plots["all"] = _save(fig, out_dir, "residuals_vs_all_regressors.png", show)

    print("Steps 5-6: plots saved (x = regressor, y = residual, red dashed line at 0):")
    for k, p in plots.items():
        print(f"  {k}: {p}")
    print("\nRead each plot for: random scatter around 0 (good), curved pattern (nonlinear), "
          "funnel shape (heteroscedasticity), clusters, and extreme residuals.")

    return {"results": res, "data": data, "regressors": used, "excluded": excluded,
            "plots": plots}


# ---------------------------------------------------------------------- #
# Example
# ---------------------------------------------------------------------- #
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = 400
    x1 = rng.uniform(0, 10, n)                     # linear effect      -> random scatter
    x2 = rng.uniform(0, 10, n)                     # quadratic effect   -> curved pattern
    x3 = rng.uniform(1, 10, n)                     # noise grows with x3 -> funnel shape
    y = 5 + 2 * x1 + 0.4 * (x2 - 5) ** 2 + 1.5 * x3 + rng.normal(0, 0.8, n) * x3
    demo = pd.DataFrame({
        "x1": x1, "x2": x2, "x3": x3,
        "region": rng.choice(["north", "south", "east"], n),   # excluded: non-numeric
        "grade": rng.integers(1, 5, n),                         # excluded: 4 unique values
        "y": y,
    })
    out = ResidualsVsRegressor(demo, target="y", out_dir="residuals_vs_regressor_plots")
    print(out["data"].head())
