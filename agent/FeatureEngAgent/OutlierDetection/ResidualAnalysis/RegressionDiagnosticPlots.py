"""
Regression residual-based diagnostic plots — statsmodels sm.graphics.

Called by the Models agent AFTER it has fitted a model. Nothing is fitted here: every function
takes the fitted statsmodels `results` (today: sm.OLS(y, X).fit()), saves a PNG and returns its path.

| No. | Function               | Statsmodels API                      | What it identifies                                                  |
|-----|------------------------|--------------------------------------|---------------------------------------------------------------------|
| 1   | InfluencePlot          | sm.graphics.influence_plot()         | Studentized residuals, leverage and influential observations        |
| 2   | LeverageResid2Plot     | sm.graphics.plot_leverage_resid2()   | High-leverage observations and large residuals                      |
| 3   | RegressExogPlot        | sm.graphics.plot_regress_exog()      | Residual patterns against individual regressors                     |
| 4   | FitPlot                | sm.graphics.plot_fit()               | Actual and fitted values against a regressor                        |
| 5   | PartialRegressionPlot  | sm.graphics.plot_partregress()       | Individual regressor influence after accounting for the others      |
| 6   | PartialRegressionGrid  | sm.graphics.plot_partregress_grid()  | Partial regression diagnostics for multiple regressors              |
| 7   | CCPRPlot               | sm.graphics.plot_ccpr()              | Nonlinearity and unusual observations for an individual regressor   |
| 8   | CCPRGrid               | sm.graphics.plot_ccpr_grid()         | Component-plus-residual plots for multiple regressors               |

RegressionDiagnosticPlots(results, out_dir) draws all eight.

Point labels in plots 1 and 2 are the index of the data the model was fitted on, so fit on
DataFrames whose index is row_id. Plots 3, 4, 5 and 7 need one regressor name (`column`).
"""

import os
import re

import matplotlib.pyplot as plt
import statsmodels.api as sm


def _regressors(results, columns=None):
    """Regressor names without the constant; `columns` limits and checks them."""
    names = list(results.model.exog_names)
    const = results.model.data.const_idx
    available = [c for i, c in enumerate(names) if i != const]
    if columns is None:
        return available
    unknown = [c for c in columns if c not in available]
    if unknown:
        raise ValueError(f"Not regressors of the fitted model: {unknown}. Regressors: {available}")
    return list(columns)


def _position(results, column):
    _regressors(results, [column])
    return list(results.model.exog_names).index(column)


def _save(fig, out_dir, name, column=None):
    os.makedirs(out_dir, exist_ok=True)
    if column is not None:
        name = f"{name}_{re.sub(r'[^0-9A-Za-z_.-]', '_', str(column))}"
    path = os.path.join(out_dir, f"{name}.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def _grid_figure(n):
    rows = (n + 1) // 2
    return plt.figure(figsize=(12, max(4, 3.5 * rows)))


def InfluencePlot(results, out_dir, criterion="cooks"):
    """1. Studentized residuals vs leverage; bubble size = Cook's distance (or criterion='dffits')."""
    fig, ax = plt.subplots(figsize=(10, 7))
    sm.graphics.influence_plot(results, criterion=criterion, ax=ax)
    return _save(fig, out_dir, "influence_plot")


def LeverageResid2Plot(results, out_dir):
    """2. Leverage vs normalized residuals squared."""
    fig, ax = plt.subplots(figsize=(10, 7))
    sm.graphics.plot_leverage_resid2(results, ax=ax)
    return _save(fig, out_dir, "leverage_resid2")


def RegressExogPlot(results, column, out_dir):
    """3. Four panels for one regressor: fit, residuals, partial regression, CCPR."""
    fig = plt.figure(figsize=(12, 9))
    sm.graphics.plot_regress_exog(results, _position(results, column), fig=fig)
    return _save(fig, out_dir, "regress_exog", column)


def FitPlot(results, column, out_dir):
    """4. Actual and fitted values against one regressor."""
    fig, ax = plt.subplots(figsize=(9, 6))
    sm.graphics.plot_fit(results, _position(results, column), ax=ax)
    return _save(fig, out_dir, "fit", column)


def PartialRegressionPlot(results, column, out_dir):
    """5. y and one regressor, both adjusted for all the other regressors."""
    pos = _position(results, column)
    X = results.model.exog
    others = [i for i in range(X.shape[1]) if i != pos]
    if not others:
        raise ValueError("A partial regression plot needs at least one other term (e.g. a constant).")
    fig, ax = plt.subplots(figsize=(9, 6))
    sm.graphics.plot_partregress(results.model.endog, X[:, pos], X[:, others], obs_labels=False, ax=ax)
    ax.set_xlabel(f"e({column} | other regressors)")
    ax.set_ylabel(f"e({results.model.endog_names} | other regressors)")
    ax.set_title(f"Partial Regression Plot: {column}")
    return _save(fig, out_dir, "partregress", column)


def PartialRegressionGrid(results, out_dir, columns=None):
    """6. Partial regression plots of several regressors in one figure."""
    pos = [_position(results, c) for c in _regressors(results, columns)]
    fig = _grid_figure(len(pos))
    sm.graphics.plot_partregress_grid(results, exog_idx=pos, fig=fig)
    return _save(fig, out_dir, "partregress_grid")


def CCPRPlot(results, column, out_dir):
    """7. Component-component plus residual plot of one regressor."""
    fig, ax = plt.subplots(figsize=(9, 6))
    sm.graphics.plot_ccpr(results, _position(results, column), ax=ax)
    return _save(fig, out_dir, "ccpr", column)


def CCPRGrid(results, out_dir, columns=None):
    """8. CCPR plots of several regressors in one figure."""
    pos = [_position(results, c) for c in _regressors(results, columns)]
    fig = _grid_figure(len(pos))
    sm.graphics.plot_ccpr_grid(results, exog_idx=pos, fig=fig)
    return _save(fig, out_dir, "ccpr_grid")


def RegressionDiagnosticPlots(results, out_dir, columns=None):
    """
    All eight plots. Returns {plot: path}, or {plot: {regressor: path}} for the plots that are
    drawn per regressor; the keys are those of planner.json residual_analysis ... diagnostic_plots.
    columns: limit the per-regressor plots and the grids to these regressors (default: all).
    """
    cols = _regressors(results, columns)
    return {
        "influence_plot": InfluencePlot(results, out_dir),
        "leverage_resid2": LeverageResid2Plot(results, out_dir),
        "regress_exog": {c: RegressExogPlot(results, c, out_dir) for c in cols},
        "fit": {c: FitPlot(results, c, out_dir) for c in cols},
        "partregress": {c: PartialRegressionPlot(results, c, out_dir) for c in cols},
        "partregress_grid": PartialRegressionGrid(results, out_dir, cols),
        "ccpr": {c: CCPRPlot(results, c, out_dir) for c in cols},
        "ccpr_grid": CCPRGrid(results, out_dir, cols),
    }
