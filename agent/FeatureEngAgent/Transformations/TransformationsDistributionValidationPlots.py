"""
Distribution validation plots after a transformation ("Feature transformation Rule.txt",
section 5 A). Written for any transformation; today it is used for Box-Cox.

No. | Plot                     | Before vs after                       | Expected observation
1   | Histogram + KDE          | original vs transformed variable      | reduced skewness, more symmetric
2   | Q-Q plot                 | original vs transformed variable      | points closer to the reference line
3   | Box plot                 | original vs transformed variable      | spread and extreme values easier to see
4   | Skewness comparison      | original vs transformed skewness      | abs(skewness) closer to 0
5   | Kurtosis comparison      | original vs transformed kurtosis      | kurtosis closer to 3 (Pearson)

Plots 6-9 (section 5 B: residuals vs fitted, scale-location, residual Q-Q, Cook's distance) need a
fitted model, so the Models agent makes them; they are listed in REGRESSION_DIAGNOSTIC_PLOTS.

API
    DistributionValidationPlots(pairs, out_dir, label="Box-Cox", lambdas=None)
        pairs   {variable: (before values, after values)}  (missing values are left out)
        lambdas {variable: λ} (optional, shown in the titles)
        Saves PNG files in out_dir and returns their paths:
        {"variables": {var: {"hist_kde", "qq", "box"}}, "skewness_comparison", "kurtosis_comparison"}
"""

import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

# Before = recessive grey, after = the series blue (same blue as the step 4 missing-value plots).
BEFORE_COLOR, AFTER_COLOR = "#9a9a9a", "#257de0"
TEXT_PRIMARY, TEXT_SECONDARY, GRID_COLOR = "#191919", "#666666", "#e6e6e6"

DISTRIBUTION_PLOTS = [
    {"no": 1, "plot": "Histogram + KDE Plot", "purpose": "Evaluate distribution shape and skewness",
     "comparison": "Original vs Box-Cox transformed regressor", "expected": "Reduced skewness and more symmetric distribution"},
    {"no": 2, "plot": "Q-Q Plot", "purpose": "Evaluate deviation from normal distribution",
     "comparison": "Original vs Box-Cox transformed regressor", "expected": "Points closer to theoretical reference line"},
    {"no": 3, "plot": "Box Plot", "purpose": "Compare median, IQR and outliers",
     "comparison": "Original vs Box-Cox transformed regressor", "expected": "Better visibility of distribution spread and extreme values"},
    {"no": 4, "plot": "Skewness Comparison Plot", "purpose": "Evaluate improvement in distribution asymmetry",
     "comparison": "Original vs transformed skewness", "expected": "Absolute skewness closer to 0"},
    {"no": 5, "plot": "Kurtosis Comparison Plot", "purpose": "Evaluate changes in tail heaviness",
     "comparison": "Original vs transformed kurtosis", "expected": "Kurtosis closer to 3 (Pearson)"},
]
REGRESSION_DIAGNOSTIC_PLOTS = [
    {"no": 6, "plot": "Residuals vs Fitted Plot", "purpose": "Detect nonlinearity and heteroscedasticity", "expected": "Random scatter around zero"},
    {"no": 7, "plot": "Scale-Location Plot", "purpose": "Evaluate constant residual variance", "expected": "Approximately horizontal pattern"},
    {"no": 8, "plot": "Residual Q-Q Plot", "purpose": "Evaluate residual normality", "expected": "Points approximately follow reference line"},
    {"no": 9, "plot": "Cook's Distance Plot", "purpose": "Identify influential observations", "expected": "No excessively influential observations"},
]


def _clean(x):
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x)]


def _safe(name):
    return re.sub(r"[^\w.-]", "_", str(name))


def _style(ax):
    ax.grid(color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_SECONDARY)


def _save(fig, path):
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _skew(x):
    return float(stats.skew(x)) if len(x) > 2 and np.ptp(x) > 0 else float("nan")


def _kurt(x):
    return float(stats.kurtosis(x, fisher=False)) if len(x) > 3 and np.ptp(x) > 0 else float("nan")


def _hist_kde(ax, x, color, title):
    ax.hist(x, bins="auto", density=True, color=color, alpha=0.6, edgecolor="white", linewidth=0.6)
    if len(np.unique(x)) > 1:
        grid = np.linspace(x.min(), x.max(), 300)
        ax.plot(grid, stats.gaussian_kde(x)(grid), color=TEXT_PRIMARY, linewidth=2, label="KDE")
        ax.legend(fontsize=8, frameon=False)
    ax.set_title(title, fontsize=10, color=TEXT_PRIMARY)
    ax.set_ylabel("density", color=TEXT_SECONDARY)
    _style(ax)


def hist_kde_plot(variable, before, after, path, label="Box-Cox", lmb=None):
    """Plot 1: histogram + KDE, original (left) vs transformed (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    _hist_kde(axes[0], before, BEFORE_COLOR, f"{variable}: original  (skew {_skew(before):.2f})")
    lam = f", λ = {lmb:g}" if lmb is not None else ""
    _hist_kde(axes[1], after, AFTER_COLOR, f"{variable}: {label}{lam}  (skew {_skew(after):.2f})")
    fig.suptitle(f"Histogram + KDE: {variable}", fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout()
    return _save(fig, path)


def qq_plot(variable, before, after, path, label="Box-Cox"):
    """Plot 2: normal Q-Q, original vs transformed. Closer to the line = closer to normal."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, x, color, name in ((axes[0], before, BEFORE_COLOR, "original"), (axes[1], after, AFTER_COLOR, label)):
        (osm, osr), (slope, intercept, _) = stats.probplot(x, dist="norm")
        ax.scatter(osm, osr, s=10, color=color, alpha=0.75, edgecolor="none")
        ax.plot(osm, slope * osm + intercept, color=TEXT_PRIMARY, linewidth=1.5, label="reference line")
        ax.set_title(f"{variable}: {name}", fontsize=10, color=TEXT_PRIMARY)
        ax.set_xlabel("theoretical quantiles", color=TEXT_SECONDARY)
        ax.set_ylabel("ordered values", color=TEXT_SECONDARY)
        ax.legend(fontsize=8, frameon=False)
        _style(ax)
    fig.suptitle(f"Normal Q-Q: {variable}", fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout()
    return _save(fig, path)


def box_plot(variable, before, after, path, label="Box-Cox"):
    """Plot 3: box plots side by side (own scales: the transformation changes the units)."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for ax, x, color, name in ((axes[0], before, BEFORE_COLOR, "original"), (axes[1], after, AFTER_COLOR, label)):
        ax.boxplot(x, orientation="horizontal", widths=0.5, patch_artist=True,
                   boxprops={"facecolor": color, "alpha": 0.6, "edgecolor": TEXT_PRIMARY},
                   medianprops={"color": TEXT_PRIMARY, "linewidth": 2},
                   flierprops={"marker": "o", "markersize": 4, "markerfacecolor": color, "markeredgecolor": "none"})
        ax.set_yticks([])
        ax.set_title(f"{variable}: {name}", fontsize=10, color=TEXT_PRIMARY)
        _style(ax)
    fig.suptitle(f"Box plot: {variable}", fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout()
    return _save(fig, path)


def _comparison(values, path, title, ylabel, reference, ref_label):
    """Plots 4 and 5: grouped bars, before vs after, for every variable."""
    names = list(values)
    b = [values[v][0] for v in names]
    a = [values[v][1] for v in names]
    xpos = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(names) + 2), 4))
    ax.bar(xpos - 0.2, b, 0.38, color=BEFORE_COLOR, label="before (original)")
    ax.bar(xpos + 0.2, a, 0.38, color=AFTER_COLOR, label="after (transformed)")
    for x, v in zip(xpos - 0.2, b):
        if np.isfinite(v):
            ax.text(x, v, f"{v:.2f}", ha="center", va="bottom" if v >= reference else "top", fontsize=7, color=TEXT_PRIMARY)
    for x, v in zip(xpos + 0.2, a):
        if np.isfinite(v):
            ax.text(x, v, f"{v:.2f}", ha="center", va="bottom" if v >= reference else "top", fontsize=7, color=TEXT_PRIMARY)
    ax.axhline(reference, color=TEXT_PRIMARY, linewidth=1, linestyle="--", label=ref_label)
    ax.set_xticks(xpos)
    ax.set_xticklabels(names, rotation=30, ha="right", color=TEXT_PRIMARY)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
    ax.set_title(title, fontsize=12, color=TEXT_PRIMARY)
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    fig.tight_layout()
    return _save(fig, path)


def DistributionValidationPlots(pairs, out_dir, label="Box-Cox", lambdas=None):
    """Plots 1-5 for every variable in pairs; returns the file paths (see the module docstring)."""
    os.makedirs(out_dir, exist_ok=True)
    lambdas = lambdas or {}
    out = {"variables": {}}
    skew, kurt = {}, {}
    for v, (before, after) in pairs.items():
        b, a = _clean(before), _clean(after)
        if len(b) < 2 or len(a) < 2:
            continue
        s = _safe(v)
        out["variables"][v] = {
            "hist_kde": hist_kde_plot(v, b, a, os.path.join(out_dir, f"hist_kde_{s}.png"), label, lambdas.get(v)),
            "qq": qq_plot(v, b, a, os.path.join(out_dir, f"qq_{s}.png"), label),
            "box": box_plot(v, b, a, os.path.join(out_dir, f"box_{s}.png"), label),
        }
        skew[v] = (_skew(b), _skew(a))
        kurt[v] = (_kurt(b), _kurt(a))
    if skew:
        out["skewness_comparison"] = _comparison(
            skew, os.path.join(out_dir, "skewness_comparison.png"),
            f"Skewness before vs after {label}", "skewness", 0.0, "0 = symmetric")
        out["kurtosis_comparison"] = _comparison(
            kurt, os.path.join(out_dir, "kurtosis_comparison.png"),
            f"Kurtosis (Pearson) before vs after {label}", "kurtosis", 3.0, "3 = normal")
    return out
