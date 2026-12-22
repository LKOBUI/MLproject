"""
Missing-value analysis

APIs
----
MissingValueDetection(endog, exog)  -> counts, %, patterns, missingness correlation (+ plots)
MCARAssessment(endog, exog)         -> Little's MCAR test (pyampute)
MARAssessment(endog, exog)          -> TODO
MNARAssessment(endog, exog)         -> TODO

Requirements: pandas, numpy, matplotlib, missingno, pyampute
    pip install missingno pyampute
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _combine(endog, exog):
    """Put endog and exog in one DataFrame (endog kept as its own column)."""
    X = pd.DataFrame(exog).copy()
    if endog is None:
        return X
    name = getattr(endog, "name", None) or "endog"
    y = pd.Series(np.asarray(endog).ravel(), index=X.index, name=name)
    return pd.concat([y, X], axis=1)


def _save(fig, out_dir, fname, show):
    path = os.path.join(out_dir, fname)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"Saved plot: {path}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return path


# ---------------------------------------------------------------------- #
# Missing Value Detection
# ---------------------------------------------------------------------- #
def MissingValueDetection(endog, exog, out_dir="missing_plots", show=False):
    """
    | Analysis                        | Library   | Function / Method                  |
    |---------------------------------|-----------|------------------------------------|
    | Missing Count                   | pandas    | df.isna().sum()                    |
    | Missing Percentage              | pandas    | df.isna().mean() * 100             |
    | Missing Pattern Analysis        | missingno | msno.matrix(), msno.dendrogram()   |
    | Missing Pattern Frequency       | pyampute  | mdPatterns().get_patterns()        |
    | Missingness Correlation         | missingno | msno.heatmap()                     |
    | Missingness Correlation Matrix  | pandas    | df.isna().astype(int).corr()       |

    Returns dict of DataFrames and saved plot paths.
    """
    df = _combine(endog, exog)
    os.makedirs(out_dir, exist_ok=True)
    result = {"plots": {}}

    # 1-2. Missing count and percentage
    summary = pd.DataFrame({
        "Missing Count": df.isna().sum(),
        "Missing %": (df.isna().mean() * 100).round(2),
        "dtype": df.dtypes.astype(str),
    }).sort_values("Missing Count", ascending=False)
    result["summary"] = summary
    total = int(df.isna().sum().sum())
    rows_any = int(df.isna().any(axis=1).sum())
    print("\n=== Missing Count & Percentage ===")
    print(summary.to_string())
    print(f"\nTotal missing cells: {total} / {df.size} ({100 * total / df.size:.2f}%)")
    print(f"Rows with any missing value: {rows_any} / {len(df)} ({100 * rows_any / len(df):.2f}%)")

    if total == 0:
        print("\nNo missing values found — pattern and correlation analysis skipped.")
        return result

    missing_cols = summary.index[summary["Missing Count"] > 0].tolist()

    # 3. Missing pattern analysis (missingno)
    try:
        import missingno as msno

        ax = msno.matrix(df, figsize=(12, 6), fontsize=10)
        ax.set_title("Missing Value Matrix", fontsize=14)
        result["plots"]["matrix"] = _save(ax.get_figure(), out_dir, "missing_matrix.png", show)

        if len(missing_cols) >= 2:
            ax = msno.dendrogram(df, figsize=(12, 6), fontsize=10)
            ax.set_title("Missingness Dendrogram", fontsize=14)
            result["plots"]["dendrogram"] = _save(ax.get_figure(), out_dir,
                                                  "missing_dendrogram.png", show)
    except ImportError:
        print("\n[missingno not installed] skipped msno.matrix / msno.dendrogram "
              "(pip install missingno)")

    # 4. Missing pattern frequency (pyampute; pandas fallback)
    print("\n=== Missing Pattern Frequency (1 = observed, 0 = missing) ===")
    try:
        from pyampute.exploration.md_patterns import mdPatterns

        patterns = mdPatterns().get_patterns(df, show_plot=False)
        print(patterns.to_string())
    except ImportError:
        print("[pyampute not installed] using pandas fallback (pip install pyampute)")
        obs = df.notna().astype(int)
        patterns = (obs.value_counts().rename("row_count").reset_index()
                    .assign(n_missing_vars=lambda t: (t[df.columns] == 0).sum(axis=1)))
        print(patterns.to_string(index=False))
    result["patterns"] = patterns

    # 5. Missingness correlation heatmap (missingno)
    if len(missing_cols) >= 2:
        try:
            import missingno as msno

            ax = msno.heatmap(df, figsize=(10, 8), fontsize=10)
            ax.set_title("Missingness Correlation (nullity)", fontsize=14)
            result["plots"]["heatmap"] = _save(ax.get_figure(), out_dir,
                                               "missing_heatmap.png", show)
        except ImportError:
            print("\n[missingno not installed] skipped msno.heatmap")

    # 6. Missingness correlation matrix (pandas) — only columns with missing values
    nullity_corr = df[missing_cols].isna().astype(int).corr()
    result["nullity_corr"] = nullity_corr
    print("\n=== Missingness Correlation Matrix (df.isna().astype(int).corr()) ===")
    print(nullity_corr.round(3).to_string())
    strong = [(a, b, nullity_corr.loc[a, b])
              for i, a in enumerate(missing_cols) for b in missing_cols[i + 1:]
              if abs(nullity_corr.loc[a, b]) >= 0.5]
    if strong:
        print("\nColumns that tend to be missing together (|corr| >= 0.5):")
        for a, b, v in strong:
            print(f"  {a} <-> {b}: {v:.3f}")
    print("Near +1: missing together · near -1: one missing when the other is present · "
          "near 0: unrelated")
    return result


# ---------------------------------------------------------------------- #
# MCAR Assessment
# ---------------------------------------------------------------------- #
def MCARAssessment(endog, exog, alpha=0.05):
    """
    Little's MCAR test (pyampute.exploration.mcar_statistical_tests.MCARTest).
    Uses numeric columns only (the test is based on means and covariances).
    """
    from pyampute.exploration.mcar_statistical_tests import MCARTest

    df = _combine(endog, exog).select_dtypes(include=["number", "bool"]).astype(float)
    if not df.isna().any().any():
        print("No missing values in numeric columns — MCAR test not applicable.")
        return None

    pvalue = MCARTest(method="little").little_mcar_test(df)

    result = {
        "test_name": "Little's MCAR Test",
        "null_hypothesis": "Missing data is MCAR",
        "alternative_hypothesis": "Missing data is not MCAR",
        "alpha": alpha,
        "p_value": float(pvalue),
        "is_mcar": bool(pvalue > alpha),
        "decision": (
            "Fail to reject H0"
            if pvalue > alpha
            else "Reject H0"
        ),
        "interpretation": (
            "MCAR is plausible"
            if pvalue > alpha
            else "Evidence against MCAR"
        ),
    }
    print("\n=== MCAR Assessment ===")
    for k, v in result.items():
        print(f"{k:24s}: {v}")
    return result


# ---------------------------------------------------------------------- #
# MAR Assessment
# ---------------------------------------------------------------------- #
def MARAssessment(endog, exog):
    # TODO: MAR assessment
    #   Libraries: statsmodels, scipy
    #   Methods  : logistic regression, statistical association tests
    raise NotImplementedError("TODO: MARAssessment")


# ---------------------------------------------------------------------- #
# MNAR Assessment
# ---------------------------------------------------------------------- #
def MNARAssessment(endog, exog):
    # TODO: MNAR assessment
    #   Libraries: statsmodels
    #   Methods  : sensitivity analysis, selection models
    raise NotImplementedError("TODO: MNARAssessment")
