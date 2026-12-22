"""
C4. Eigenvalue-based diagnostics (eigenvalues of the correlation matrix of X)

| Metric                        | Formula                 | Threshold                               |
|-------------------------------|-------------------------|-----------------------------------------|
| Eigenvalues                   | λ1 ≥ ... ≥ λp           | λ close to 0 -> near-linear dependency  |
| Condition Number (κ)          | sqrt(λ_max / λ_min)     | < 10 OK · 10–30 moderate · > 30 severe  |
| Condition Index (CI_k)        | sqrt(λ_max / λ_k)       | > 30 -> collinear dimension             |
| Sum of reciprocal eigenvalues | Σ 1/λ_k                 | > 5p signals a problem                  |
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm


def _ci_level(v):
    if v < 10:
        return "OK"
    if v <= 30:
        return "Moderate"
    return "Severe"


def EigenvalueBasedDiagnostics(endog, exog, near_zero=0.01):
    """
    Parameters
    ----------
    endog : array-like   target (used for row alignment and statsmodels condition number)
    exog : DataFrame     predictors (numeric, no constant)
    near_zero : float    eigenvalues below this are flagged as near-linear dependencies

    Returns
    -------
    eig_df : DataFrame   eigenvalue, condition index and flag per dimension,
                         plus the eigenvector loadings (which features make up the dimension)
    summary : dict       condition number, sum of reciprocals, thresholds and verdicts
    """
    X = pd.DataFrame(exog).select_dtypes("number")
    y = pd.Series(np.asarray(endog).ravel(), index=X.index, name="y")
    data = pd.concat([y, X], axis=1).dropna()
    y, X = data["y"], data[X.columns]
    p = X.shape[1]

    # Standardize and take eigenvalues of the correlation matrix
    Xs = (X - X.mean()) / X.std()
    R = np.corrcoef(Xs.values, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(R)
    order = np.argsort(eigvals)[::-1]               # λ1 ≥ ... ≥ λp
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    eigvals_safe = np.clip(eigvals, 1e-12, None)

    cond_number = np.sqrt(eigvals_safe.max() / eigvals_safe.min())
    cond_index = np.sqrt(eigvals_safe.max() / eigvals_safe)
    sum_recip = np.sum(1 / eigvals_safe)

    eig_df = pd.DataFrame({
        "Dimension": np.arange(1, p + 1),
        "Eigenvalue": eigvals,
        "Condition Index": cond_index,
        "CI level": [_ci_level(c) for c in cond_index],
        "Near-zero λ": eigvals < near_zero,
    })
    loadings = pd.DataFrame(eigvecs.T, columns=[f"vec_{c}" for c in X.columns])
    eig_df = pd.concat([eig_df, loadings], axis=1)

    # statsmodels reference (condition number of the design matrix incl. constant, unscaled)
    sm_cond = sm.OLS(y, sm.add_constant(X, has_constant="add")).fit().condition_number

    summary = {
        "n_features": p,
        "condition_number": cond_number,
        "condition_number_level": _ci_level(cond_number),
        "max_condition_index": cond_index.max(),
        "collinear_dimensions (CI > 30)": int((cond_index > 30).sum()),
        "near_zero_eigenvalues": int((eigvals < near_zero).sum()),
        "sum_reciprocal_eigenvalues": sum_recip,
        "threshold_5p": 5 * p,
        "sum_reciprocal_verdict": "Problem" if sum_recip > 5 * p else "OK",
        "statsmodels_condition_number (raw X + const)": sm_cond,
    }

    print("\n=== Eigenvalue-based Diagnostics ===")
    print(eig_df.iloc[:, :5].round(4).to_string(index=False))
    print("\nEigenvector loadings (large |loading| on a high-CI dimension = involved feature):")
    print(eig_df[["Dimension"] + list(loadings.columns)].round(3).to_string(index=False))
    print("\n--- Summary ---")
    print(f"Condition Number κ = sqrt(λmax/λmin) = {cond_number:.4f} -> {summary['condition_number_level']}"
          "   (< 10 OK · 10–30 moderate · > 30 severe)")
    print(f"Max Condition Index = {cond_index.max():.4f}; dimensions with CI > 30: "
          f"{summary['collinear_dimensions (CI > 30)']}")
    print(f"Eigenvalues < {near_zero} (near-linear dependency): {summary['near_zero_eigenvalues']}")
    print(f"Sum of reciprocal eigenvalues = {sum_recip:.4f} vs 5p = {5 * p} -> "
          f"{summary['sum_reciprocal_verdict']}")
    print(f"statsmodels results.condition_number (raw X + const) = {sm_cond:.4f}")
    return eig_df, summary
