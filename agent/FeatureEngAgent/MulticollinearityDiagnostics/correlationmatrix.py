"""
C6. Determinant of the correlation matrix

|R| lies between 0 and 1.
    |R| = 1          -> predictors are orthogonal (no multicollinearity)
    |R| close to 0   -> strong multicollinearity
    |R| < 1e-5       -> severe multicollinearity
    |R| = 0          -> perfect multicollinearity (singular matrix)
"""

import numpy as np
import pandas as pd


def correlationmatrix(endog, exog, severe_threshold=1e-5, moderate_threshold=0.1):
    """
    Parameters
    ----------
    endog : array-like   target (only used to align/drop rows with missing values)
    exog : DataFrame     predictors (numeric)
    severe_threshold : float     |R| below this -> severe
    moderate_threshold : float   |R| below this -> strong/moderate (rule of thumb)

    Returns
    -------
    result : dict  {'correlation_matrix', 'determinant', 'log_determinant', 'interpretation'}
    """
    X = pd.DataFrame(exog).select_dtypes("number")
    y = pd.Series(np.asarray(endog).ravel(), index=X.index, name="y")
    X = X.loc[pd.concat([y, X], axis=1).dropna().index]

    R = X.corr()
    det_R = np.linalg.det(R.values)
    sign, logdet = np.linalg.slogdet(R.values)   # stable for very small determinants

    if det_R <= 0 or sign <= 0:
        interp = "Perfect multicollinearity (singular correlation matrix)"
    elif det_R < severe_threshold:
        interp = "Severe multicollinearity"
    elif det_R < moderate_threshold:
        interp = "Strong multicollinearity"
    elif det_R < 0.5:
        interp = "Some multicollinearity"
    else:
        interp = "Little or no multicollinearity (close to orthogonal)"

    print("\n=== Correlation Matrix ===")
    print(R.round(3).to_string())
    print("\n=== Determinant of the Correlation Matrix ===")
    print(f"|R|      = {det_R:.6e}")
    print(f"ln|R|    = {logdet:.4f}")
    print(f"Result   : {interp}")
    print("Rule     : |R| = 1 orthogonal · near 0 strong · < 1e-5 severe · 0 perfect")

    return {"correlation_matrix": R, "determinant": det_R,
            "log_determinant": logdet, "interpretation": interp}
