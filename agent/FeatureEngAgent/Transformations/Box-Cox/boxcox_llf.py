"""
Box-Cox Transformation using scipy.stats.boxcox_llf()

One API per step (see BoxCox_steps.txt):
    1. VariableIdentification
    2. DataValidation
    3. DistributionAnalysis            (original)
    4. LambdaOptimization              grid search over lambda with boxcox_llf
    5. ApplyBoxCox
    6. PostTransformationAnalysis
    7. MulticollinearityAnalysis
    8. RegressionModelValidation       default models: statsmodels OLS + sklearn LinearRegression
       UserProvidedRegressionsModels   TODO
    9. InverseTransformation
    BoxCoxPipeline                     runs steps 1-9 on a DataFrame

All plots are saved as PNG files in `out_dir` (default "boxcox_plots").

Box-Cox:  y(λ) = (x^λ - 1) / λ   if λ ≠ 0
          y(λ) = ln(x)           if λ = 0      (x must be > 0)
"""

import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.special import inv_boxcox
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from statsmodels.stats.diagnostic import het_breuschpagan, linear_rainbow
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import jarque_bera

SUFFIX = "_boxcox"


def _save(fig, out_dir, name, show=False):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"Saved plot: {path}")
    if show:
        plt.show()
    plt.close(fig)
    return path


def _grid(n):
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)
    return fig, axes.flatten()


def _hist_kde(ax, x, title, color="steelblue"):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    ax.hist(x, bins="auto", density=True, alpha=0.55, color=color, edgecolor="white")
    if len(np.unique(x)) > 1:
        grid = np.linspace(x.min(), x.max(), 300)
        ax.plot(grid, stats.gaussian_kde(x)(grid), color="black", lw=1.8, label="KDE")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)


# ====================================================================== #
# Step 1 — Variable Identification
# ====================================================================== #
def VariableIdentification(df, target=None, exclude=None, min_unique=10):
    """
    - Regressors: numeric columns except the target (X1..Xn)
    - Target: `target`, or the last numeric column if not given
    - Continuous variables to transform: numeric, not boolean/binary, more than
      `min_unique` distinct values

    Returns dict: target, regressors, continuous_regressors, skipped
    """
    num = [c for c in df.select_dtypes("number").columns
           if not pd.api.types.is_bool_dtype(df[c])]
    if exclude:
        num = [c for c in num if c not in set(exclude)]
    if target is None:
        if not num:
            raise ValueError("No numeric columns found.")
        target = num[-1]
        print(f"No target given — using the last numeric column: '{target}'")
    if target not in df.columns:
        raise ValueError(f"Target '{target}' not found")
    if not pd.api.types.is_numeric_dtype(df[target]) or df[target].nunique() <= min_unique:
        raise TypeError(f"Target '{target}' must be continuous numeric for Box-Cox regression.")

    regressors = [c for c in num if c != target]
    continuous = [c for c in regressors if df[c].nunique(dropna=True) > min_unique]
    skipped = [c for c in regressors if c not in continuous]
    non_numeric = [c for c in df.columns if c not in num and c != target]

    print("\n=== Step 1: Variable Identification ===")
    print(f"Target (Y)                     : {target}")
    print(f"Numerical regressors (X)       : {regressors}")
    print(f"Continuous regressors to transform: {continuous}")
    if skipped:
        print(f"Not transformed (binary/discrete, ≤{min_unique} unique): {skipped}")
    if non_numeric:
        print(f"Non-numeric columns ignored    : {non_numeric}")
    return {"target": target, "regressors": regressors,
            "continuous_regressors": continuous, "skipped": skipped,
            "variables": continuous + [target]}


# ====================================================================== #
# Step 2 — Data Validation
# ====================================================================== #
def DataValidation(df, variables, shift_epsilon=1.0, drop_invalid=True):
    """
    Checks NaN, ±Inf, zero and negative values. Variables with min ≤ 0 get a
    positive shift so that min(x + shift) = shift_epsilon.

    Returns (validated DataFrame copy, shifts {var: shift}, report DataFrame)
    Rows with NaN/Inf in the selected variables are dropped if drop_invalid=True.
    """
    rows, shifts = [], {}
    for v in variables:
        s = pd.to_numeric(df[v], errors="coerce")
        finite = s[np.isfinite(s)]
        mn = finite.min() if len(finite) else np.nan
        shift = float(shift_epsilon - mn) if mn <= 0 else 0.0
        shifts[v] = shift
        rows.append({"variable": v, "NaN": int(s.isna().sum()),
                     "+Inf": int(np.isposinf(s).sum()), "-Inf": int(np.isneginf(s).sum()),
                     "zeros": int((s == 0).sum()), "negatives": int((s < 0).sum()),
                     "min": mn, "strictly_positive": bool(mn > 0), "shift_applied": shift})
    report = pd.DataFrame(rows).set_index("variable")

    out = df.copy()
    out[variables] = out[variables].replace([np.inf, -np.inf], np.nan)
    bad = out[variables].isna().any(axis=1)
    if drop_invalid and bad.any():
        out = out.loc[~bad]

    print("\n=== Step 2: Data Validation ===")
    print(report.round(4).to_string())
    if bad.any():
        print(f"Rows with NaN/Inf in selected variables: {int(bad.sum())} "
              f"{'(dropped)' if drop_invalid else '(kept — Box-Cox will fail on them)'}")
    shifted = {k: v for k, v in shifts.items() if v}
    print(f"Positive shift applied: {shifted if shifted else 'none (all strictly positive)'}")
    return out, shifts, report


# ====================================================================== #
# Step 3 / 6 — Distribution analysis
# ====================================================================== #
def distribution_stats(df, variables):
    return pd.DataFrame({
        "mean": df[variables].mean(), "median": df[variables].median(),
        "std": df[variables].std(), "skewness": df[variables].skew(),
        "kurtosis": df[variables].kurt(),          # excess kurtosis (normal = 0)
    })


def DistributionAnalysis(df, variables, label="original", out_dir="boxcox_plots", show=False):
    """
    Mean, median, std, skewness, (excess) kurtosis + histogram/KDE plot per variable.
    Returns stats DataFrame.
    """
    st = distribution_stats(df, variables)
    print(f"\n=== Distribution Analysis ({label}) ===")
    print(st.round(4).to_string())
    print("Skewness: |s| < 0.5 ~symmetric · 0.5–1 moderate · > 1 high")

    fig, axes = _grid(len(variables))
    for ax, v in zip(axes, variables):
        _hist_kde(ax, df[v], f"{v}\nskew={st.loc[v, 'skewness']:.3f}",
                  "steelblue" if label == "original" else "seagreen")
    for ax in axes[len(variables):]:
        ax.set_visible(False)
    fig.suptitle(f"Histogram + KDE ({label})", fontsize=13)
    fig.tight_layout()
    _save(fig, out_dir, f"hist_kde_{label}.png", show)
    return st


# ====================================================================== #
# Step 4 — Lambda Optimization
# ====================================================================== #
def lambda_grid(lambda_min=-3.0, lambda_max=3.0, step=0.25):
    """Candidate λ values: -3 to +3, step 0.25 -> 25 candidates."""
    return np.round(np.arange(lambda_min, lambda_max + step / 2, step), 10)


def select_lambda_llf(x, lambda_min=-3.0, lambda_max=3.0, step=0.25):
    """
    One variable, no plots (used by the pipeline, PipelineGenerator/planner.py):
    scipy.stats.boxcox_llf(λ, x) for every candidate λ; the λ with the highest log-likelihood wins.
    x must be finite and strictly positive (missing values already left out).
    Returns (selected λ, max_llf, llf array over the grid).
    """
    x = np.asarray(x, dtype=float)
    if np.any(x <= 0):
        raise ValueError("values <= 0: Box-Cox needs strictly positive values")
    lambdas = lambda_grid(lambda_min, lambda_max, step)
    llf = np.array([stats.boxcox_llf(l, x) for l in lambdas])
    i = int(np.nanargmax(llf))
    return float(lambdas[i]), float(llf[i]), llf


def LambdaOptimization(df, variables, shifts=None, lambda_min=-3.0, lambda_max=3.0, step=0.25,
                       out_dir="boxcox_plots", show=False):
    """
    Grid search: for every variable independently, compute
    scipy.stats.boxcox_llf(lmb, x + shift) for each candidate λ and pick the max.

    Returns (optimal_lambdas {var: λ}, llf_table DataFrame [λ × variable])
    """
    shifts = shifts or {}
    lambdas = lambda_grid(lambda_min, lambda_max, step)
    table = pd.DataFrame(index=pd.Index(lambdas, name="lambda"))
    optimal, mle_ref = {}, {}
    for v in variables:
        x = df[v].to_numpy(dtype=float) + shifts.get(v, 0.0)
        if np.any(x <= 0):
            raise ValueError(f"'{v}' has non-positive values after shift — run DataValidation.")
        optimal[v], _, llf = select_lambda_llf(x, lambda_min, lambda_max, step)
        table[v] = llf
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mle_ref[v] = float(stats.boxcox_normmax(x, method="mle"))

    print(f"\n=== Step 4: Lambda Optimization (grid {lambda_min} to {lambda_max}, "
          f"step {step}, {len(lambdas)} candidates) ===")
    summary = pd.DataFrame({
        "optimal_lambda (grid)": optimal,
        "max_log_likelihood": {v: table[v].max() for v in variables},
        "continuous MLE λ (reference)": mle_ref,
    })
    summary["interpretation"] = [_lambda_meaning(l) for l in summary["optimal_lambda (grid)"]]
    print(summary.round(4).to_string())
    edge = [v for v, l in optimal.items() if l in (lambdas[0], lambdas[-1])]
    if edge:
        print(f"Note: optimum at the edge of the grid for {edge} — consider a wider range.")

    fig, axes = _grid(len(variables))
    for ax, v in zip(axes, variables):
        ax.plot(lambdas, table[v], marker="o", ms=3)
        ax.axvline(optimal[v], color="red", ls="--", label=f"λ* = {optimal[v]}")
        ax.set_title(v, fontsize=10)
        ax.set_xlabel("λ")
        ax.set_ylabel("log-likelihood")
        ax.legend(fontsize=8)
    for ax in axes[len(variables):]:
        ax.set_visible(False)
    fig.suptitle("Box-Cox log-likelihood vs λ (scipy.stats.boxcox_llf)", fontsize=13)
    fig.tight_layout()
    _save(fig, out_dir, "lambda_loglikelihood.png", show)
    return optimal, table


def _lambda_meaning(l):
    named = {-2: "1/x²", -1: "reciprocal 1/x", -0.5: "1/√x", 0: "log(x)", 0.5: "√x",
             1: "none (linear)", 2: "x²", 3: "x³"}
    return named.get(l, f"x^{l}")


# ====================================================================== #
# Step 5 — Apply Box-Cox
# ====================================================================== #
def ApplyBoxCox(df, lambdas, shifts=None, suffix=SUFFIX):
    """
    Adds <var>_boxcox columns (originals preserved).
    Returns (DataFrame with new columns, params {var: {"lambda", "shift", "column"}})
    """
    shifts = shifts or {}
    out = df.copy()
    params = {}
    for v, lmb in lambdas.items():
        x = out[v].to_numpy(dtype=float) + shifts.get(v, 0.0)
        out[v + suffix] = stats.boxcox(x, lmbda=lmb)
        params[v] = {"lambda": lmb, "shift": shifts.get(v, 0.0), "column": v + suffix}
    print("\n=== Step 5: Apply Box-Cox Transformation ===")
    print(pd.DataFrame(params).T.to_string())
    print("Original columns preserved; transformed columns end with "
          f"'{suffix}'.")
    return out, params


# ====================================================================== #
# Step 6 — Post-transformation analysis
# ====================================================================== #
def _normality(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    res = {}
    if 3 <= len(x) <= 5000:
        res["shapiro_p"] = stats.shapiro(x).pvalue
    if len(x) >= 20:
        res["dagostino_p"] = stats.normaltest(x).pvalue
    return res


def PostTransformationAnalysis(df, params, original_stats=None, alpha=0.05,
                               out_dir="boxcox_plots", show=False):
    """
    Transformed stats, before/after comparison, skewness reduction, normality tests
    (Shapiro-Wilk for n ≤ 5000, D'Agostino K²), histogram/KDE and Q-Q plots.
    Returns comparison DataFrame.
    """
    orig = list(params)
    trans = [params[v]["column"] for v in orig]
    if original_stats is None:
        original_stats = distribution_stats(df, orig)
    new = DistributionAnalysis(df, trans, "transformed", out_dir, show)

    rows = []
    for v, t in zip(orig, trans):
        n0, n1 = _normality(df[v]), _normality(df[t])
        s0, s1 = original_stats.loc[v, "skewness"], new.loc[t, "skewness"]
        rows.append({
            "variable": v, "lambda": params[v]["lambda"],
            "skew_before": s0, "skew_after": s1,
            "skew_reduction_%": 100 * (abs(s0) - abs(s1)) / abs(s0) if s0 else np.nan,
            "kurt_before": original_stats.loc[v, "kurtosis"], "kurt_after": new.loc[t, "kurtosis"],
            "shapiro_p_before": n0.get("shapiro_p", np.nan),
            "shapiro_p_after": n1.get("shapiro_p", np.nan),
            "dagostino_p_before": n0.get("dagostino_p", np.nan),
            "dagostino_p_after": n1.get("dagostino_p", np.nan),
        })
    comp = pd.DataFrame(rows).set_index("variable")
    p_col = "shapiro_p_after" if comp["shapiro_p_after"].notna().all() else "dagostino_p_after"
    comp["normal_after (p>alpha)"] = comp[p_col] > alpha
    comp["improved"] = comp["skew_after"].abs() < comp["skew_before"].abs()

    print("\n=== Step 6: Post-Transformation Comparison ===")
    print(comp.round(4).to_string())
    print(f"Normality tests: H0 = normal; p > {alpha} -> no evidence against normality.")

    # side-by-side histograms
    n = len(orig)
    fig, axes = plt.subplots(n, 2, figsize=(10, 3.2 * n), squeeze=False)
    for i, (v, t) in enumerate(zip(orig, trans)):
        _hist_kde(axes[i, 0], df[v], f"{v} (original) skew={comp.loc[v, 'skew_before']:.2f}")
        _hist_kde(axes[i, 1], df[t], f"{t} (λ={params[v]['lambda']}) "
                  f"skew={comp.loc[v, 'skew_after']:.2f}", "seagreen")
    fig.suptitle("Original vs Box-Cox transformed", fontsize=13)
    fig.tight_layout()
    _save(fig, out_dir, "hist_kde_before_after.png", show)

    # Q-Q plots
    fig, axes = plt.subplots(n, 2, figsize=(10, 3.2 * n), squeeze=False)
    for i, (v, t) in enumerate(zip(orig, trans)):
        stats.probplot(df[v].dropna(), dist="norm", plot=axes[i, 0])
        axes[i, 0].set_title(f"Q-Q {v} (original)", fontsize=10)
        stats.probplot(df[t].dropna(), dist="norm", plot=axes[i, 1])
        axes[i, 1].set_title(f"Q-Q {t}", fontsize=10)
    fig.suptitle("Normal Q-Q plots: before vs after", fontsize=13)
    fig.tight_layout()
    _save(fig, out_dir, "qq_before_after.png", show)

    # skewness bar chart
    fig, ax = plt.subplots(figsize=(max(6, 1.2 * n), 4))
    xpos = np.arange(n)
    ax.bar(xpos - 0.2, comp["skew_before"], 0.4, label="before", color="steelblue")
    ax.bar(xpos + 0.2, comp["skew_after"], 0.4, label="after", color="seagreen")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(xpos)
    ax.set_xticklabels(orig, rotation=30, ha="right")
    ax.set_ylabel("skewness")
    ax.set_title("Skewness before vs after Box-Cox")
    ax.legend()
    fig.tight_layout()
    _save(fig, out_dir, "skewness_before_after.png", show)
    return comp


# ====================================================================== #
# Step 7 — Multicollinearity
# ====================================================================== #
def _vif(X):
    Xc = sm.add_constant(X, has_constant="add")
    return pd.Series([variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])],
                     index=X.columns)


def MulticollinearityAnalysis(df, regressors_original, regressors_transformed, threshold=0.8,
                              out_dir="boxcox_plots", show=False):
    """
    Correlation matrices before/after, their difference, VIF before/after and
    highly correlated pairs (|r| > threshold) after transformation.
    """
    c0 = df[regressors_original].corr()
    c1 = df[regressors_transformed].corr()
    diff = pd.DataFrame(c1.values - c0.values, index=regressors_original,
                        columns=regressors_original)
    vif = pd.DataFrame({"VIF_before": _vif(df[regressors_original]).values,
                        "VIF_after": _vif(df[regressors_transformed]).values},
                       index=regressors_original)

    pairs = []
    for i, a in enumerate(regressors_transformed):
        for b in regressors_transformed[i + 1:]:
            r = c1.loc[a, b]
            if abs(r) > threshold:
                pairs.append((a, b, round(r, 4)))

    print("\n=== Step 7: Multicollinearity Analysis ===")
    print("Correlation (transformed):")
    print(c1.round(3).to_string())
    print("\nChange in correlation (after - before):")
    print(diff.round(3).to_string())
    print("\nVIF before vs after (>5 high, >10 severe):")
    print(vif.round(3).to_string())
    print(f"\nHighly correlated transformed pairs (|r| > {threshold}): {pairs or 'none'}")

    if len(regressors_original) >= 2:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
        for ax, m, t, cmap, lim in [(axes[0], c0, "Original", "coolwarm", 1),
                                    (axes[1], c1, "Transformed", "coolwarm", 1),
                                    (axes[2], diff, "Difference (after-before)", "PuOr",
                                     max(0.05, float(np.abs(diff.values).max())))]:
            im = ax.imshow(m.values, cmap=cmap, vmin=-lim, vmax=lim)
            ax.set_xticks(range(len(m)))
            ax.set_yticks(range(len(m)))
            ax.set_xticklabels(regressors_original, rotation=45, ha="right", fontsize=8)
            ax.set_yticklabels(regressors_original, fontsize=8)
            for i in range(len(m)):
                for j in range(len(m)):
                    ax.text(j, i, f"{m.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
            ax.set_title(t)
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        _save(fig, out_dir, "correlation_before_after.png", show)

    return {"corr_original": c0, "corr_transformed": c1, "corr_difference": diff,
            "vif": vif, "high_corr_pairs": pairs}


# ====================================================================== #
# Step 8 — Regression Model Validation
# ====================================================================== #
def _metrics(y, yhat, p):
    n = len(y)
    r2 = r2_score(y, yhat)
    return {"R2": r2, "Adj_R2": 1 - (1 - r2) * (n - 1) / (n - p - 1) if n - p - 1 > 0 else np.nan,
            "RMSE": float(np.sqrt(mean_squared_error(y, yhat))),
            "MAE": float(mean_absolute_error(y, yhat))}


def _residual_tests(ols_res):
    resid = ols_res.resid
    jb_stat, jb_p, _, _ = jarque_bera(resid)
    out = {"JB_p (normality)": jb_p}
    if len(resid) <= 5000:
        out["Shapiro_p (normality)"] = stats.shapiro(resid).pvalue
    out["BreuschPagan_p (homoscedasticity)"] = het_breuschpagan(resid, ols_res.model.exog)[1]
    try:
        out["Rainbow_p (linearity)"] = linear_rainbow(ols_res)[1]
    except Exception:
        out["Rainbow_p (linearity)"] = np.nan
    return out


def _residual_plots(results, out_dir, show):
    """results: {label: fitted statsmodels OLS}"""
    n = len(results)
    fig, axes = plt.subplots(n, 3, figsize=(16, 4.2 * n), squeeze=False)
    for i, (label, res) in enumerate(results.items()):
        fitted, resid = res.fittedvalues, res.resid
        std_resid = res.get_influence().resid_studentized_internal
        ax = axes[i, 0]
        ax.scatter(fitted, resid, s=10, alpha=0.6)
        ax.axhline(0, color="red", ls="--")
        ax.set(title=f"{label}: Residuals vs Fitted", xlabel="fitted", ylabel="residual")
        stats.probplot(resid, dist="norm", plot=axes[i, 1])
        axes[i, 1].set_title(f"{label}: Q-Q of residuals")
        ax = axes[i, 2]
        ax.scatter(fitted, np.sqrt(np.abs(std_resid)), s=10, alpha=0.6)
        ax.set(title=f"{label}: Scale-Location", xlabel="fitted", ylabel="√|std. residual|")
    fig.tight_layout()
    return _save(fig, out_dir, "residual_analysis_before_after.png", show)


def RegressionModelValidation(df, regressors_original, target_original,
                              regressors_transformed, target_transformed,
                              test_size=0.2, random_state=42, alpha=0.05,
                              out_dir="boxcox_plots", show=False):
    """
    Default models: statsmodels OLS and sklearn LinearRegression, each fitted
    BEFORE (original X, Y) and AFTER (transformed X, Y) transformation.

    - Hold-out (test_size) R², Adj. R², RMSE, MAE  (on each model's own target scale)
    - Residual analysis on the OLS fit (full data): Jarque-Bera / Shapiro normality,
      Breusch-Pagan heteroscedasticity, Rainbow linearity test, residual plots
    Returns dict with metrics, residual tests, fitted models and test-set predictions.
    """
    idx_train, idx_test = train_test_split(df.index, test_size=test_size,
                                           random_state=random_state)
    setups = {"Before": (regressors_original, target_original),
              "After": (regressors_transformed, target_transformed)}
    metrics, tests, ols_full, preds = [], {}, {}, {}

    for label, (X_cols, y_col) in setups.items():
        X, y = df[X_cols], df[y_col]
        Xtr, Xte, ytr, yte = X.loc[idx_train], X.loc[idx_test], y.loc[idx_train], y.loc[idx_test]
        p = len(X_cols)

        ols = sm.OLS(ytr, sm.add_constant(Xtr, has_constant="add")).fit()
        ols_pred = ols.predict(sm.add_constant(Xte, has_constant="add"))
        lr = LinearRegression().fit(Xtr, ytr)
        lr_pred = lr.predict(Xte)

        metrics.append({"model": "OLS (statsmodels)", "stage": label, **_metrics(yte, ols_pred, p)})
        metrics.append({"model": "LinearRegression (sklearn)", "stage": label,
                        **_metrics(yte, lr_pred, p)})
        preds[label] = {"OLS": pd.Series(np.asarray(ols_pred), index=idx_test),
                        "LinearRegression": pd.Series(lr_pred, index=idx_test),
                        "models": {"OLS": ols, "LinearRegression": lr}}

        full = sm.OLS(y, sm.add_constant(X, has_constant="add")).fit()
        ols_full[label] = full
        tests[label] = _residual_tests(full)

    metrics = pd.DataFrame(metrics).set_index(["model", "stage"])
    tests = pd.DataFrame(tests)

    print(f"\n=== Step 8: Regression Model Validation (hold-out {test_size:.0%}) ===")
    print(metrics.round(4).to_string())
    print("Note: 'After' metrics are on the Box-Cox target scale — RMSE/MAE are not comparable "
          "with 'Before'; see Step 9 for the original-scale comparison. R² is comparable "
          "in spirit only.")
    print("\nResidual diagnostics (OLS, full data) — p-values; H0: assumption holds:")
    print(tests.round(4).to_string())
    for label in tests.columns:
        failed = [k.split(" ")[0] for k, v in tests[label].items() if pd.notna(v) and v < alpha]
        print(f"  {label}: {'assumptions violated -> ' + ', '.join(failed) if failed else 'no violations at alpha=' + str(alpha)}")
    _residual_plots(ols_full, out_dir, show)

    return {"metrics": metrics, "residual_tests": tests, "ols_full": ols_full,
            "predictions": preds, "test_index": idx_test}


def UserProvidedRegressionsModels(df, models, regressors_original, target_original,
                                  regressors_transformed, target_transformed, **kwargs):
    # TODO: Regression Model Validation with user-provided regression models.
    #       `models` e.g. {"Ridge": Ridge(alpha=1.0), "Lasso": Lasso(alpha=0.1), ...}
    #       Fit each before/after transformation, evaluate R², Adj. R², RMSE, MAE,
    #       residual analysis, and compare (same outputs as RegressionModelValidation).
    raise NotImplementedError("TODO: UserProvidedRegressionsModels")


# ====================================================================== #
# Step 9 — Inverse Transformation
# ====================================================================== #
def InverseTransformation(predictions_transformed, target_params, y_true_original=None,
                          before_predictions=None):
    """
    y = inv_boxcox(y_bc, λ) - shift

    Parameters
    ----------
    predictions_transformed : array/Series on the Box-Cox scale
    target_params : {"lambda", "shift"} of the target (from ApplyBoxCox params)
    y_true_original : optional true target on the original scale for evaluation
    before_predictions : optional predictions from the untransformed model, for comparison

    Returns (predictions on original scale, metrics DataFrame or None)
    """
    lmb, shift = target_params["lambda"], target_params["shift"]
    yb = np.asarray(predictions_transformed, dtype=float)
    if lmb != 0:
        invalid = (lmb * yb + 1) <= 0
        if invalid.any():
            print(f"Warning: {int(invalid.sum())} prediction(s) outside the invertible range "
                  "(λ·y + 1 ≤ 0) — clipped.")
            yb = np.where(invalid, (1e-9 - 1) / lmb, yb)
    y_orig = inv_boxcox(yb, lmb) - shift
    if isinstance(predictions_transformed, pd.Series):
        y_orig = pd.Series(y_orig, index=predictions_transformed.index)

    print("\n=== Step 9: Inverse Transformation ===")
    print(f"Target λ = {lmb}, shift = {shift} -> y = inv_boxcox(y_bc, λ) - shift")
    metrics = None
    if y_true_original is not None:
        yt = np.asarray(y_true_original, dtype=float)
        rows = {"After Box-Cox (back-transformed)": {
            "R2": r2_score(yt, y_orig), "RMSE": float(np.sqrt(mean_squared_error(yt, y_orig))),
            "MAE": float(mean_absolute_error(yt, y_orig))}}
        if before_predictions is not None:
            bp = np.asarray(before_predictions, dtype=float)
            rows["Before (original model)"] = {
                "R2": r2_score(yt, bp), "RMSE": float(np.sqrt(mean_squared_error(yt, bp))),
                "MAE": float(mean_absolute_error(yt, bp))}
        metrics = pd.DataFrame(rows).T
        print("Evaluation on the ORIGINAL target scale (hold-out):")
        print(metrics.round(4).to_string())
        print("Note: back-transformed predictions estimate the median of Y, not the mean.")
    return y_orig, metrics


def _pred_plot(y_true, preds, out_dir, show):
    fig, axes = plt.subplots(1, len(preds), figsize=(6 * len(preds), 5), squeeze=False)
    lo = min(np.min(y_true), *(np.min(p) for p in preds.values()))
    hi = max(np.max(y_true), *(np.max(p) for p in preds.values()))
    for ax, (label, p) in zip(axes[0], preds.items()):
        ax.scatter(y_true, p, s=12, alpha=0.6)
        ax.plot([lo, hi], [lo, hi], "r--")
        ax.set(title=f"{label}\nR²={r2_score(y_true, p):.3f}", xlabel="actual", ylabel="predicted")
    fig.suptitle("Actual vs predicted on original target scale (hold-out)", fontsize=12)
    fig.tight_layout()
    return _save(fig, out_dir, "actual_vs_predicted_original_scale.png", show)


# ====================================================================== #
# Pipeline
# ====================================================================== #
def BoxCoxPipeline(df, target=None, exclude=None, lambda_min=-3.0, lambda_max=3.0, step=0.25,
                   shift_epsilon=1.0, test_size=0.2, random_state=42,
                   out_dir="boxcox_plots", show=False):
    """
    Run steps 1-9 on a DataFrame. Returns dict with every step's output,
    including 'data' (original + *_boxcox columns) and 'params' (λ and shift per variable).
    """
    v = VariableIdentification(df, target, exclude)
    tgt, regs, cont = v["target"], v["regressors"], v["continuous_regressors"]
    variables = v["variables"]

    data, shifts, validation = DataValidation(df, variables, shift_epsilon)
    data = data.loc[data[regs + [tgt]].notna().all(axis=1)] if regs else data
    print("\n=== Step 3: Original Distribution Analysis ===")
    orig_stats = DistributionAnalysis(data, variables, "original", out_dir, show)
    lambdas, llf = LambdaOptimization(data, variables, shifts, lambda_min, lambda_max, step,
                                      out_dir, show)
    data, params = ApplyBoxCox(data, lambdas, shifts)
    print("\n=== Step 6: Post-Transformation Distribution Analysis ===")
    comparison = PostTransformationAnalysis(data, params, orig_stats, out_dir=out_dir, show=show)

    regs_t = [params[c]["column"] if c in params else c for c in regs]
    multi = (MulticollinearityAnalysis(data, regs, regs_t, out_dir=out_dir, show=show)
             if len(regs) >= 1 else None)

    validation_res = RegressionModelValidation(data, regs, tgt, regs_t, params[tgt]["column"],
                                               test_size, random_state, out_dir=out_dir, show=show)

    test_idx = validation_res["test_index"]
    y_true = data.loc[test_idx, tgt]
    inverse = {}
    plot_preds = {}
    for m in ("OLS", "LinearRegression"):
        print(f"\n--- {m} ---")
        y_back, met = InverseTransformation(validation_res["predictions"]["After"][m],
                                            params[tgt], y_true,
                                            validation_res["predictions"]["Before"][m])
        inverse[m] = {"predictions": y_back, "metrics": met}
    plot_preds["Before (OLS)"] = validation_res["predictions"]["Before"]["OLS"].values
    plot_preds["After Box-Cox, back-transformed (OLS)"] = inverse["OLS"]["predictions"].values
    _pred_plot(y_true.values, plot_preds, out_dir, show)

    return {"variables": v, "validation": validation, "shifts": shifts,
            "original_stats": orig_stats, "llf_table": llf, "lambdas": lambdas,
            "data": data, "params": params, "comparison": comparison,
            "multicollinearity": multi, "regression": validation_res, "inverse": inverse}
