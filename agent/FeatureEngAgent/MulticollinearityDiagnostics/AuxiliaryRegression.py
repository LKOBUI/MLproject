"""
C3. Auxiliary regression R² and Klein's rule of thumb

For each predictor X_j: regress X_j on all the other predictors -> R²_j.
Klein's rule: collinearity is troublesome if any auxiliary R²_j exceeds the
overall R² of the main model (y regressed on all X).
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm


def AuxiliaryRegression(endog, exog):
    """
    Parameters
    ----------
    endog : array-like   target
    exog : DataFrame     predictors (numeric, no constant)

    Returns
    -------
    aux_df : DataFrame   auxiliary R², adj R², F-test p-value, VIF, Klein flag
    main_r2 : float      R² of the main model
    """
    X = pd.DataFrame(exog).select_dtypes("number")
    y = pd.Series(np.asarray(endog).ravel(), index=X.index, name="y")
    data = pd.concat([y, X], axis=1).dropna()
    y, X = data["y"], data[X.columns]

    main = sm.OLS(y, sm.add_constant(X, has_constant="add")).fit()
    main_r2 = main.rsquared

    rows = []
    for col in X.columns:
        others = X.drop(columns=col)
        aux = sm.OLS(X[col], sm.add_constant(others, has_constant="add")).fit()
        r2 = aux.rsquared
        rows.append({
            "Feature": col,
            "Auxiliary R²": r2,
            "Adj. R²": aux.rsquared_adj,
            "F p-value": aux.f_pvalue,
            "VIF": 1 / (1 - r2) if r2 < 1 else np.inf,
            "R²_j > Main R²": r2 > main_r2,
            "Klein's rule": "Troublesome" if r2 > main_r2 else "OK",
        })
    aux_df = pd.DataFrame(rows).sort_values("Auxiliary R²", ascending=False)\
                               .reset_index(drop=True)

    print("\n=== Auxiliary Regressions (X_j ~ other X) ===")
    print(f"Main model R² (y ~ all X): {main_r2:.4f}")
    print(aux_df.round(4).to_string(index=False))
    bad = aux_df.loc[aux_df["R²_j > Main R²"], "Feature"].tolist()
    if bad:
        print(f"\nKlein's rule: collinearity is TROUBLESOME for {bad} "
              f"(auxiliary R² > main R² = {main_r2:.4f}).")
    else:
        print("\nKlein's rule: no auxiliary R² exceeds the main R² — collinearity not troublesome.")
    return aux_df, main_r2
