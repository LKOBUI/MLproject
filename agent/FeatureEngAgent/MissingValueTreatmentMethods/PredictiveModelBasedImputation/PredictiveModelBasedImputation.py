"""
Predictive model-based imputation with sklearn IterativeImputer

APIs
----
PredictiveModelBasedImputation(data, estimator)   one copy per selected regressor
mice()                                            TODO

IterativeImputer models each column with missing values as a function of the
other columns and iterates (round-robin) until the imputations converge.
Only numeric columns are imputed; non-numeric columns are kept unchanged.

Each run writes <dataset name>_IterativeImputer_<Regressor>.<original extension>.
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.linear_model import BayesianRidge, Lasso, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset_io import load_dataset, save_dataset  # noqa: E402


def _estimators(random_state):
    return {
        "LinearRegression": lambda: LinearRegression(),
        "BayesianRidge": lambda: BayesianRidge(),
        "Ridge": lambda: Ridge(alpha=1.0),
        "Lasso": lambda: Lasso(alpha=0.1, max_iter=10000),
        "RandomForest": lambda: RandomForestRegressor(n_estimators=100, n_jobs=-1,
                                                      random_state=random_state),
        "ExtraTrees": lambda: ExtraTreesRegressor(n_estimators=100, n_jobs=-1,
                                                  random_state=random_state),
        "GradientBoosting": lambda: GradientBoostingRegressor(random_state=random_state),
        "KNN": lambda: KNeighborsRegressor(n_neighbors=5),
    }


# accepted spellings -> canonical name
_ALIASES = {
    "linear": "LinearRegression", "linearregression": "LinearRegression",
    "linear regression": "LinearRegression",
    "bayesianridge": "BayesianRidge", "bayesian ridge": "BayesianRidge",
    "ridge": "Ridge", "ridge regression": "Ridge",
    "lasso": "Lasso", "lasso regression": "Lasso",
    "randomforest": "RandomForest", "random forest": "RandomForest", "rf": "RandomForest",
    "extratrees": "ExtraTrees", "extra trees": "ExtraTrees",
    "gradientboosting": "GradientBoosting", "gradient boosting": "GradientBoosting",
    "gbr": "GradientBoosting",
    "knn": "KNN", "knn regression": "KNN", "kneighbors": "KNN",
}


def PredictiveModelBasedImputation(data, estimator="BayesianRidge", max_iter=10,
                                   random_state=0, round_integers=True,
                                   dataset_name=None, fmt="csv", out_dir=None):
    """
    Parameters
    ----------
    data : str (file path) or DataFrame
        Complete dataset (features and target together).
    estimator : str or list of str, or 'all'
        LinearRegression, BayesianRidge, Ridge, Lasso, RandomForest,
        ExtraTrees, GradientBoosting, KNN  (case-insensitive, spaces allowed)
    max_iter : int
        Maximum imputation rounds for IterativeImputer.
    round_integers : bool
        Round imputed values in columns whose observed values are all whole numbers.
    dataset_name, fmt, out_dir : see dataset_io.load_dataset

    Returns
    -------
    dict {method_name: {"data": DataFrame, "path": saved file path, "n_iter": int}}
    """
    df, meta = load_dataset(data, dataset_name, fmt, out_dir)
    registry = _estimators(random_state)

    names = [estimator] if isinstance(estimator, str) else list(estimator)
    if any(n.lower() == "all" for n in names):
        names = list(registry)
    canon = []
    for n in names:
        key = _ALIASES.get(n.lower().strip(), n)
        if key not in registry:
            raise ValueError(f"Unknown estimator '{n}'. Choose from {list(registry)} or 'all'")
        canon.append(key)

    num_cols = df.select_dtypes("number").columns.tolist()
    other_cols = [c for c in df.columns if c not in num_cols]
    miss_num = [c for c in num_cols if df[c].isna().any()]
    miss_other = [c for c in other_cols if df[c].isna().any()]

    print(f"Dataset '{meta['name']}' shape {df.shape}, missing cells {int(df.isna().sum().sum())}")
    print(f"Numeric columns imputed: {miss_num if miss_num else 'none'}")
    if miss_other:
        print(f"Non-numeric columns with missing values NOT imputed: {miss_other} "
              "(encode them first or use mode imputation)")
    if not miss_num:
        print("No missing values in numeric columns — nothing to impute.")
        return {}
    integer_like = [c for c in miss_num
                    if np.all(np.mod(df[c].dropna(), 1) == 0)] if round_integers else []

    results = {}
    for name in canon:
        method = f"IterativeImputer_{name}"
        imputer = IterativeImputer(estimator=registry[name](), max_iter=max_iter,
                                   random_state=random_state)
        out = df.copy()
        out[num_cols] = imputer.fit_transform(df[num_cols])
        for c in integer_like:
            out[c] = out[c].round()
        converged = imputer.n_iter_ < max_iter
        print(f"\n--- {method} --- rounds: {imputer.n_iter_}"
              f"{'' if converged else ' (reached max_iter; may not have converged)'}")
        print(f"Missing cells: {int(df.isna().sum().sum())} -> {int(out.isna().sum().sum())}")
        results[method] = {"data": out, "path": save_dataset(out, meta, method),
                           "n_iter": int(imputer.n_iter_)}
    return results


def mice():
    # TODO: MICE (Multiple Imputation by Chained Equations) — create several
    #       imputed datasets and pool results (e.g. statsmodels.imputation.mice).
    raise NotImplementedError("TODO: mice")
