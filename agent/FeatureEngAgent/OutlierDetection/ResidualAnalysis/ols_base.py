"""
Shared OLS setup for residual / leverage / influence diagnostics.

- These diagnostics are valid for OLS models ONLY. A warning is always emitted.
- A categorical target raises an error.
- A fitted model passed via `results` must be a statsmodels OLS result.
"""

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.outliers_influence import OLSInfluence

OLS_WARNING = ("Residual-, leverage- and influence-based outlier detection is supported "
               "for OLS (ordinary least squares) models only. Other models (GLM, logistic, "
               "WLS, robust, tree-based, ...) are NOT supported.")


class OLSOnlyWarning(UserWarning):
    pass


# always show the warning (do not let Python de-duplicate it)
warnings.simplefilter("always", OLSOnlyWarning)


def _check_target(y):
    s = pd.Series(y)
    if (isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == bool
            or pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
        raise TypeError(f"Categorical target (dtype '{s.dtype}') is not supported: "
                        "these diagnostics require a continuous target and an OLS model.")
    if s.dropna().nunique() <= 2:
        raise TypeError("Target has 2 or fewer unique values (binary/categorical). "
                        "Not supported: use a continuous target with an OLS model.")


def fit_ols(endog=None, exog=None, results=None, add_constant=True):
    """
    Either pass endog + exog (OLS is fitted here) or a fitted statsmodels OLS `results`.

    Returns dict: results, influence (OLSInfluence), X (DataFrame incl. constant), n, p, index
    """
    warnings.warn(OLS_WARNING, OLSOnlyWarning, stacklevel=3)

    if results is not None:
        if not isinstance(results.model, OLS) or type(results.model) is not OLS:
            raise TypeError(f"Model '{type(results.model).__name__}' is not supported; "
                            "only statsmodels OLS results are accepted.")
        _check_target(results.model.endog)
        X = pd.DataFrame(results.model.exog, columns=results.model.exog_names,
                         index=getattr(results.model.data, "row_labels", None))
    else:
        if endog is None or exog is None:
            raise ValueError("Provide endog and exog, or a fitted OLS `results`.")
        _check_target(endog)
        X = pd.DataFrame(exog).copy()
        non_num = X.select_dtypes(exclude=["number", "bool"]).columns.tolist()
        if non_num:
            raise TypeError(f"Non-numeric predictors {non_num}: encode them before fitting OLS.")
        X = X.astype(float)
        y = pd.Series(np.asarray(endog, dtype=float).ravel(), index=X.index, name="y")
        data = pd.concat([y, X], axis=1).dropna()
        if len(data) < len(X):
            print(f"Dropped {len(X) - len(data)} row(s) with missing values.")
        y, X = data["y"], data[X.columns]
        if add_constant:
            X = sm.add_constant(X, has_constant="add")
        results = sm.OLS(y, X).fit()

    influence = OLSInfluence(results)
    n = int(results.nobs)
    p = int(results.df_model + results.k_constant)   # estimated parameters incl. intercept
    return {"results": results, "influence": influence, "X": X, "n": n, "p": p,
            "index": X.index}


def print_flagged(title, rule, values, mask, index, max_show=50):
    """Print the index labels where mask is True, with their values."""
    mask = np.asarray(mask)
    flagged = pd.Series(np.asarray(values)[mask], index=np.asarray(index)[mask])
    print(f"\n{title}  [{rule}]")
    print(f"Flagged: {mask.sum()} of {len(mask)} ({100 * mask.mean():.2f}%)")
    if mask.any():
        order = flagged.abs().sort_values(ascending=False).index
        print("Index (value): " + ", ".join(f"{i} ({flagged[i]:.4g})"
                                            for i in order[:max_show]))
        if mask.sum() > max_show:
            print(f"... and {mask.sum() - max_show} more")
    return flagged.index.tolist()
