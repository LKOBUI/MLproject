"""
LinearityTest
=============
Checks the linearity assumption of a multiple linear regression model.

Steps:
    1. Fit a baseline Multiple Linear Regression (OLS) of endog on exog.
    2. Draw Component-Plus-Residual (CCPR / partial residual) plots, one per predictor.

Component-Plus-Residual for predictor X_j:
    partial_residual_j = residuals + beta_j * X_j
Plotting partial_residual_j against X_j shows the effect of X_j after
accounting for the other predictors.
    - Points follow the straight line (beta_j * X_j)  -> linear relation OK
    - Points curve away from the line (LOWESS bends)  -> non-linearity; consider
      a transformation (log, sqrt, polynomial, spline) of X_j
"""

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.nonparametric.smoothers_lowess import lowess


class LinearityTest:
    """
    Parameters
    ----------
    endog : array-like (n,)
        Target / dependent variable.
    exog : array-like or DataFrame (n, p)
        Predictors / independent variables (numeric). Do NOT include a constant;
        it is added automatically.
    """

    def __init__(self, endog, exog):
        self.exog = self._to_frame(exog)
        self.endog = pd.Series(np.asarray(endog).ravel(), index=self.exog.index,
                               name=getattr(endog, "name", None) or "y")
        if len(self.endog) != len(self.exog):
            raise ValueError("endog and exog must have the same number of rows.")

        # Drop rows with missing values in either endog or exog
        data = pd.concat([self.endog, self.exog], axis=1).dropna()
        self.endog = data[self.endog.name]
        self.exog = data[self.exog.columns]

        self.model = None
        self.results = None

    @staticmethod
    def _to_frame(exog):
        if isinstance(exog, pd.DataFrame):
            return exog.select_dtypes("number").copy()
        if isinstance(exog, pd.Series):
            return exog.to_frame()
        arr = np.asarray(exog)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return pd.DataFrame(arr, columns=[f"x{i + 1}" for i in range(arr.shape[1])])

    # ------------------------------------------------------------------ #
    # 1. Baseline model
    # ------------------------------------------------------------------ #
    def fit(self):
        """Fit the baseline Multiple Linear Regression (OLS with intercept)."""
        X = sm.add_constant(self.exog, has_constant="add")
        self.model = sm.OLS(self.endog, X)
        self.results = self.model.fit()
        return self.results

    def summary(self):
        self._check_fitted()
        return self.results.summary()

    # ------------------------------------------------------------------ #
    # 2. Component-Plus-Residual plots
    # ------------------------------------------------------------------ #
    def partial_residuals(self):
        """DataFrame of component-plus-residual values for every predictor."""
        self._check_fitted()
        resid = self.results.resid
        return pd.DataFrame({c: resid + self.results.params[c] * self.exog[c]
                             for c in self.exog.columns})

    def plot_ccpr(self, columns=None, ncols=3, lowess_frac=2 / 3,
                  figsize_per_plot=(5, 4), save_path=None, show=True):
        """
        Component-Plus-Residual plot per predictor.

        Each subplot shows:
            - scatter of partial residuals vs X_j
            - red line   : linear component beta_j * X_j (what the model assumes)
            - green curve: LOWESS smooth (what the data shows)
        A clear gap/bend between the two lines indicates non-linearity.
        """
        self._check_fitted()
        columns = list(columns) if columns is not None else list(self.exog.columns)
        pr = self.partial_residuals()

        ncols = min(ncols, len(columns))
        nrows = math.ceil(len(columns) / ncols)
        fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                                 figsize=(figsize_per_plot[0] * ncols,
                                          figsize_per_plot[1] * nrows))

        for ax, col in zip(axes.flat, columns):
            x = self.exog[col].values
            y = pr[col].values
            beta = self.results.params[col]
            order = np.argsort(x)

            ax.scatter(x, y, s=12, alpha=0.5, color="steelblue", label="Partial residual")
            ax.plot(x[order], beta * x[order], color="red", lw=2,
                    label=f"Linear fit (β={beta:.3g})")
            smooth = lowess(y, x, frac=lowess_frac)
            ax.plot(smooth[:, 0], smooth[:, 1], color="green", lw=2, ls="--", label="LOWESS")

            ax.set_title(f"CCPR: {col}")
            ax.set_xlabel(col)
            ax.set_ylabel("Component + Residual")
            ax.legend(fontsize=8)

        for ax in list(axes.flat)[len(columns):]:
            ax.set_visible(False)

        fig.suptitle("Component-Plus-Residual Plots", fontsize=14)
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=120, bbox_inches="tight")
        if show:
            plt.show()
        return fig

    def _check_fitted(self):
        if self.results is None:
            raise RuntimeError("Call fit() first.")


# ---------------------------------------------------------------------- #
# Example
# ---------------------------------------------------------------------- #
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n = 300
    df = pd.DataFrame({
        "x1": rng.uniform(0, 10, n),   # linear effect
        "x2": rng.uniform(0, 10, n),   # quadratic effect (non-linear)
        "x3": rng.uniform(1, 10, n),   # log effect (non-linear)
    })
    df["y"] = (3 + 2.0 * df["x1"] + 0.5 * df["x2"] ** 2
               + 4.0 * np.log(df["x3"]) + rng.normal(0, 2, n))

    lt = LinearityTest(endog=df["y"], exog=df[["x1", "x2", "x3"]])
    lt.fit()
    print(lt.summary())

    # Expect: x1 straight line; x2 curved upward; x3 concave curve
    lt.plot_ccpr(save_path="ccpr_plots.png")
