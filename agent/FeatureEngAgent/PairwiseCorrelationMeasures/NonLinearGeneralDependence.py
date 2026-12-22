"""
A3. Non-linear and general dependence

| Method                  | Detects                                   | Library used here            |
|-------------------------|-------------------------------------------|------------------------------|
| Distance correlation    | Any dependence; dCor = 0 iff independent   | NumPy (own implementation)   |
| Mutual Information (MI) | Any dependence, in nats; NMI to compare    | scikit-learn                 |
| Correlation ratio (η)   | Non-linear association, categorical→numeric| NumPy + SciPy (ANOVA F-test) |

SciPy/NumPy have no built-in distance correlation or MI estimator for
continuous data, so dCor is implemented in NumPy and MI uses
sklearn.feature_selection.mutual_info_regression. p-values for dCor and MI come
from permutation tests (shuffle endog, recompute).
"""

import numpy as np
import pandas as pd
from scipy import stats


def _prep(endog, exog):
    X = pd.DataFrame(exog).select_dtypes(include=["number", "bool"]).astype(float)
    y = pd.Series(np.asarray(endog, dtype=float).ravel(), index=X.index, name="y")
    return y, X


def _pair(y, x):
    d = pd.concat([y, x], axis=1).dropna()
    return d.iloc[:, 0].to_numpy(), d.iloc[:, 1].to_numpy()


def _level(v, cuts=(0.1, 0.3, 0.5)):
    if v < cuts[0]:
        return "Negligible"
    if v < cuts[1]:
        return "Weak"
    if v < cuts[2]:
        return "Moderate"
    return "Strong"


# ---------------------------------------------------------------------- #
# Distance correlation (Székely, Rizzo & Bakirov 2007)
# ---------------------------------------------------------------------- #
def _centered_dist(v):
    d = np.abs(v[:, None] - v[None, :])
    return d - d.mean(axis=0) - d.mean(axis=1)[:, None] + d.mean()


def _dcor_value(a, b):
    A, B = _centered_dist(a), _centered_dist(b)
    dcov2 = (A * B).mean()
    dvar = np.sqrt((A * A).mean() * (B * B).mean())
    return 0.0 if dvar <= 0 else float(np.sqrt(max(dcov2, 0) / dvar))


def dCor(endog, exog, alpha=0.05, n_permutations=499, max_n=3000, random_state=0):
    """
    Distance correlation of endog with each feature, plus permutation p-value.
    Memory is O(n²); rows are randomly subsampled to max_n if larger.

    Conclusion: dCor ∈ [0, 1]; 0 if and only if independent. A significant dCor
    with a small |Pearson r| indicates a non-linear relationship.
    """
    rng = np.random.default_rng(random_state)
    y, X = _prep(endog, exog)
    rows = []
    for col in X.columns:
        a, b = _pair(y, X[col])
        if len(a) > max_n:
            idx = rng.choice(len(a), max_n, replace=False)
            a, b = a[idx], b[idx]
        stat = _dcor_value(a, b)
        perm = np.array([_dcor_value(rng.permutation(a), b) for _ in range(n_permutations)])
        p = (np.sum(perm >= stat) + 1) / (n_permutations + 1)
        r = stats.pearsonr(a, b).statistic if np.std(a) > 0 and np.std(b) > 0 else np.nan
        if p >= alpha:
            concl = "No significant dependence (consistent with independence)"
        elif abs(r) < 0.3 and stat >= 0.3:
            concl = f"Significant {_level(stat).lower()} dependence, mostly NON-LINEAR (dCor >> |r|)"
        else:
            concl = f"Significant {_level(stat).lower()} dependence"
        rows.append({"Feature": col, "n": len(a), "dCor": stat, "p-value (perm)": p,
                     "Pearson |r|": abs(r), "Strength": _level(stat), "Conclusion": concl})
    res = pd.DataFrame(rows)
    print(f"\n=== Distance correlation (NumPy, {n_permutations} permutations) ===")
    print(res.round(4).to_string(index=False))
    print("dCor = 0 iff independent; dCor much larger than |r| -> non-linear relationship.")
    return res


# ---------------------------------------------------------------------- #
# Mutual information
# ---------------------------------------------------------------------- #
def mi_(endog, exog, alpha=0.05, n_neighbors=3, n_permutations=199, random_state=0):
    """
    Mutual information (k-NN estimator, sklearn mutual_info_regression) between
    endog and each feature, in nats, with a permutation p-value.

    Also reports:
      - NMI     = MI / sqrt(H(X)·H(Y)) using histogram entropies (0..1, comparable)
      - Linfoot information coefficient = sqrt(1 - exp(-2·MI)), on the |r| scale
        (equals |r| for bivariate normal data)
    Conclusion: MI = 0 iff independent; MI is unbounded so compare NMI/Linfoot.
    """
    from sklearn.feature_selection import mutual_info_regression

    rng = np.random.default_rng(random_state)
    y, X = _prep(endog, exog)

    def entropy_hist(v):
        counts, _ = np.histogram(v, bins="fd" if len(np.unique(v)) > 10 else len(np.unique(v)))
        pk = counts[counts > 0] / counts.sum()
        return -np.sum(pk * np.log(pk))

    rows = []
    for col in X.columns:
        a, b = _pair(y, X[col])
        disc = len(np.unique(b)) <= 10
        mi = float(mutual_info_regression(b.reshape(-1, 1), a, discrete_features=disc,
                                          n_neighbors=n_neighbors, random_state=random_state)[0])
        perm = np.array([mutual_info_regression(b.reshape(-1, 1), rng.permutation(a),
                                                discrete_features=disc, n_neighbors=n_neighbors,
                                                random_state=random_state)[0]
                         for _ in range(n_permutations)])
        p = (np.sum(perm >= mi) + 1) / (n_permutations + 1)
        # histogram-based MI for NMI (same estimator for numerator and denominator)
        joint, _, _ = np.histogram2d(a, b, bins=min(20, max(2, int(np.sqrt(len(a) / 5)))))
        pxy = joint / joint.sum()
        px, py = pxy.sum(1, keepdims=True), pxy.sum(0, keepdims=True)
        nz = pxy > 0
        mi_hist = np.sum(pxy[nz] * np.log(pxy[nz] / (px @ py)[nz]))
        hx = -np.sum(px[px > 0] * np.log(px[px > 0]))
        hy = -np.sum(py[py > 0] * np.log(py[py > 0]))
        nmi = mi_hist / np.sqrt(hx * hy) if hx > 0 and hy > 0 else 0.0
        linfoot = np.sqrt(1 - np.exp(-2 * mi))
        concl = (f"Significant {_level(linfoot).lower()} dependence" if p < alpha
                 else "No significant dependence")
        rows.append({"Feature": col, "n": len(a), "MI (nats)": mi, "p-value (perm)": p,
                     "NMI (hist)": nmi, "Linfoot IC": linfoot, "Strength": _level(linfoot),
                     "Conclusion": concl})
    res = pd.DataFrame(rows).sort_values("MI (nats)", ascending=False).reset_index(drop=True)
    print(f"\n=== Mutual information (sklearn k-NN, {n_permutations} permutations) ===")
    print(res.round(4).to_string(index=False))
    print("MI = 0 iff independent; MI is unbounded -> compare NMI or Linfoot IC (|r| scale).")
    return res


# ---------------------------------------------------------------------- #
# Correlation ratio η
# ---------------------------------------------------------------------- #
def CorrelationRatio(endog, exog, alpha=0.05, max_categories=10, n_bins=10):
    """
    Correlation ratio η of numeric endog given each feature as categories.
    η² = between-group variance / total variance (SciPy one-way ANOVA for p-value).

    - Feature with ≤ max_categories unique values -> used as categories directly
    - Continuous feature -> binned into n_bins quantile bins
    Conclusion: η ∈ [0, 1]. Since η² ≥ r², a gap η² - r² > 0.05 indicates a
    non-linear relationship that Pearson misses.
    """
    y, X = _prep(endog, exog)
    rows = []
    for col in X.columns:
        a, b = _pair(y, X[col])
        uniq = np.unique(b)
        if len(uniq) <= max_categories:
            groups_key, how = b, "categorical"
        else:
            groups_key = pd.qcut(b, q=n_bins, labels=False, duplicates="drop")
            how = f"binned ({len(np.unique(groups_key))} quantile bins)"
        groups = [a[groups_key == g] for g in np.unique(groups_key)]
        groups = [g for g in groups if len(g) > 0]
        ss_total = np.sum((a - a.mean()) ** 2)
        ss_between = sum(len(g) * (g.mean() - a.mean()) ** 2 for g in groups)
        eta2 = ss_between / ss_total if ss_total > 0 else 0.0
        p = stats.f_oneway(*groups).pvalue if len(groups) > 1 else np.nan
        r2 = stats.pearsonr(a, b).statistic ** 2 if np.std(b) > 0 else np.nan
        if not (p < alpha):
            concl = "No significant association"
        elif eta2 - r2 > 0.05:
            concl = f"Significant {_level(np.sqrt(eta2)).lower()} association, NON-LINEAR (η² > r²)"
        else:
            concl = f"Significant {_level(np.sqrt(eta2)).lower()} association, mostly linear"
        rows.append({"Feature": col, "Grouping": how, "n": len(a), "eta": np.sqrt(eta2),
                     "eta²": eta2, "r²": r2, "eta²-r²": eta2 - r2,
                     "ANOVA p-value": p, "Conclusion": concl})
    res = pd.DataFrame(rows)
    print(f"\n=== Correlation ratio η (endog | feature) (alpha={alpha}) ===")
    print(res.round(4).to_string(index=False))
    print("η² = between-group / total variance; η² - r² > 0.05 -> non-linearity.")
    return res
