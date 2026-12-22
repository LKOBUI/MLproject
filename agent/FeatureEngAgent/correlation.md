# Correlation & Multicollinearity — Statistical Methods for Numerical Data

A reference of statistical methods for measuring **correlation** (the relationship between two variables) and detecting **multicollinearity** (redundancy among three or more predictors) in numerical datasets.

---

## Part A — Pairwise Correlation Measures

### A1. Linear correlation

| Method | Measures | Assumptions | Range | Python |
|---|---|---|---|---|
| **Pearson's r** | Linear association | Continuous data, roughly bivariate normal, no strong outliers | −1 to 1 | `df.corr('pearson')`, `scipy.stats.pearsonr` |
| **Point-biserial r** | Continuous vs binary (0/1) variable | Same as Pearson; it is Pearson with one dichotomous variable | −1 to 1 | `scipy.stats.pointbiserialr` |
| **Biserial r** | Continuous vs a binary variable that was cut from a continuous latent one | Latent variable is normal | −1 to 1 | custom / `pingouin` |

**Pearson formula:** `r = cov(X,Y) / (σX · σY)`

### A2. Rank-based (monotonic, non-parametric)

| Method | Measures | Notes | Python |
|---|---|---|---|
| **Spearman's ρ** | Monotonic association | Pearson on ranks; robust to outliers and non-normal data | `df.corr('spearman')`, `scipy.stats.spearmanr` |
| **Kendall's τ (τ-a, τ-b, τ-c)** | Concordant vs discordant pairs | Better for small samples and many ties; easier to interpret as a probability | `df.corr('kendall')`, `scipy.stats.kendalltau` |
| **Goodman–Kruskal γ** | Ordinal association that ignores ties | Ordinal/binned numeric data | custom |
| **Somers' D** | Asymmetric ordinal association | Directional (Y given X) | `scipy.stats.somersd` |

### A3. Non-linear and general dependence

| Method | Detects | Notes | Python |
|---|---|---|---|
| **Distance correlation (dCor)** | Any dependence, linear or non-linear | dCor = 0 **if and only if** the variables are independent | `dcor.distance_correlation` |
| **Mutual Information (MI)** | Any dependence, measured in information units | Unbounded; normalize to compare (NMI) | `sklearn.feature_selection.mutual_info_regression` |
| **Maximal Information Coefficient (MIC)** | Functional relationships, including non-monotonic | Part of the MINE statistics | `minepy.MINE` |
| **Chatterjee's ξ (xi)** | Whether Y is a function of X | Asymmetric; simple and fast; 2020 method | `scipy.stats.chatterjeexi` (SciPy ≥ 1.15) |
| **Hoeffding's D** | Non-monotonic dependence | Rank-based; sensitive to complex patterns | custom / R `Hmisc::hoeffd` |
| **Phi-K (φK)** | Works across mixed types (numeric, ordinal, categorical) | Based on a bivariate-normal approximation | `phik` |
| **Correlation ratio (η)** | Non-linear association, categorical → numeric | η² = between-group variance / total variance | custom |
| **HSIC** (Hilbert–Schmidt Independence Criterion) | Kernel-based dependence | Good for high-dimensional data | `hyppo` |

### A4. Controlling for other variables

| Method | Description | Python |
|---|---|---|
| **Partial correlation** | Correlation of X and Y after removing the effect of Z from **both** | `pingouin.partial_corr`, `df.pcorr()` (pingouin) |
| **Semi-partial (part) correlation** | Removes the effect of Z from **only one** variable | `pingouin.partial_corr(..., x_covar=...)` |
| **Precision matrix** | Inverse of the covariance matrix; its off-diagonal entries give the partial correlations of all pairs | `np.linalg.inv(cov)`, `sklearn.covariance.GraphicalLasso` |

Partial correlation from the precision matrix P: `ρ_ij·rest = −P_ij / √(P_ii · P_jj)`

### A5. Latent or ordinal variants

| Method | Use case |
|---|---|
| **Polychoric correlation** | Two ordinal variables assumed to come from latent normal variables |
| **Polyserial correlation** | One continuous and one ordinal variable |
| **Tetrachoric correlation** | Two binary variables assumed to come from latent normal variables |

### A6. Robust correlation (resistant to outliers)

| Method | Python |
|---|---|
| **Biweight midcorrelation** | `astropy.stats.biweight_midcorrelation`, `pingouin.corr(method='bicor')` |
| **Percentage bend correlation** | `pingouin.corr(method='percbend')` |
| **Shepherd's pi** (Spearman after removing outliers by Mahalanobis distance) | `pingouin.corr(method='shepherd')` |
| **Skipped correlation** | `pingouin.corr(method='skipped')` |
| **MCD-based correlation** (Minimum Covariance Determinant) | `sklearn.covariance.MinCovDet` |

---

## Part B — Significance Testing of Correlations

| Test | Purpose |
|---|---|
| **t-test for r** | H₀: ρ = 0. `t = r·√(n−2) / √(1−r²)`, with df = n−2 |
| **Fisher's z-transformation** | Confidence interval for r: `z = ½·ln((1+r)/(1−r))`, SE = 1/√(n−3) |
| **Fisher z-test (independent samples)** | Compares two correlations from different samples |
| **Steiger's / Williams' / Hotelling's test** | Compares two **dependent** correlations that share a variable (r₁₂ vs r₁₃) |
| **Permutation test** | Distribution-free p-value for any correlation statistic |
| **Bootstrap confidence interval** | Interval for any measure, including dCor, MI and ξ |
| **Multiple-testing correction** | Bonferroni, Holm, or Benjamini–Hochberg FDR when you test the whole matrix (`statsmodels.stats.multitest.multipletests`) |

### Matrix-level tests

| Test | Hypothesis / use |
|---|---|
| **Bartlett's test of sphericity** | H₀: the correlation matrix is the identity matrix (no correlations at all). Rejecting H₀ means there is enough correlation for PCA or factor analysis. `factor_analyzer.calculate_bartlett_sphericity` |
| **Kaiser–Meyer–Olkin (KMO) / MSA** | Proportion of variance that may be shared. Above 0.8 is good; below 0.5 is unacceptable. `factor_analyzer.calculate_kmo` |
| **Box's M test** | Equality of covariance matrices across groups |
| **Jennrich test** | Equality of two correlation matrices |
| **Mantel test** | Correlation between two distance matrices |

---

## Part C — Multicollinearity Diagnostics

### C1. Pairwise screening (a first pass only)

- **Correlation matrix / heatmap**: flag pairs with |r| > 0.8–0.9.
- **Limitation:** this misses multicollinearity that involves three or more variables. For example, X₃ ≈ X₁ + X₂ can exist while every pairwise r is moderate.

### C2. Variance Inflation Factor (VIF) & Tolerance — the most widely used

For each predictor Xⱼ, regress it on all the other predictors (the *auxiliary regression*) to get R²ⱼ:

```
VIFⱼ = 1 / (1 − R²ⱼ)
Toleranceⱼ = 1 − R²ⱼ = 1 / VIFⱼ
```

| VIF | Interpretation |
|---|---|
| 1 | No collinearity |
| 1–5 | Moderate |
| 5–10 | High (needs attention) |
| > 10 | Severe |

A tolerance below 0.1 (or 0.2 under a stricter rule) signals a problem.

```python
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

X_c = add_constant(X)
vif = pd.DataFrame({
    "feature": X_c.columns,
    "VIF": [variance_inflation_factor(X_c.values, i) for i in range(X_c.shape[1])]
}).query("feature != 'const'")
```

> Always include a constant (intercept). Without one, the VIFs are wrong.

**VIF variants**

- **GVIF (Generalized VIF):** for predictors with several degrees of freedom, such as one-hot encoded categoricals or polynomial terms. Compare `GVIF^(1/(2·df))` against √5 or √10. Available in R as `car::vif`.
- **CVIF (Corrected VIF):** adjusts VIF for the correlation structure and sample size.

### C3. Auxiliary regression R²

- Regress each Xⱼ on the remaining X's.
- **Klein's rule of thumb:** collinearity is troublesome if any auxiliary R²ⱼ exceeds the overall R² of the main model.

### C4. Eigenvalue-based diagnostics

Compute the eigenvalues λ of the correlation matrix of X (or of the scaled X'X).

| Metric | Formula | Threshold |
|---|---|---|
| **Eigenvalues** | λ₁ ≥ … ≥ λₚ | λ close to 0 means a near-linear dependency |
| **Condition Number (κ)** | `√(λ_max / λ_min)` | < 10 OK · 10–30 moderate · > 30 severe |
| **Condition Index (CIₖ)** | `√(λ_max / λₖ)`, one value per dimension | > 30 indicates a collinear dimension |
| **Sum of reciprocal eigenvalues** | `Σ 1/λₖ` | Greater than 5p signals a problem |

```python
import numpy as np
Xs = (X - X.mean()) / X.std()
eig = np.linalg.eigvalsh(np.corrcoef(Xs.T))
cond_number = np.sqrt(eig.max() / eig.min())
cond_index = np.sqrt(eig.max() / eig)
# statsmodels: results.condition_number
```

### C5. Belsley–Kuh–Welsch Variance Decomposition Proportions (VDP)

- For each condition index, compute the proportion of each coefficient's variance that is tied to that dimension.
- **Rule:** a condition index above 30 **and** two or more variables with VDP above 0.5 on that same dimension identifies *which* variables are collinear.
- This is the most informative diagnostic for locating the source of the problem.
- Available in R as `olsrr::ols_eigen_cindex` and `mctest::eigprop`; in Python, implement it from the SVD of the column-scaled X.

### C6. Determinant of the correlation matrix

- `|R|` ranges from 0 to 1. A value of 1 means the variables are orthogonal; a value near 0 (for example, below 1e-5) means severe multicollinearity.
- `np.linalg.det(X.corr())`

### C7. Farrar–Glauber Test (a formal hypothesis test)

A three-stage test:

1. **Chi-square test:** is multicollinearity present at all?
   `χ² = −[n − 1 − (2p + 5)/6] · ln|R|`, with df = p(p−1)/2
2. **F-test:** *which* variables are collinear? This uses an F-statistic based on each variable's auxiliary R².
3. **t-test:** *the pattern*, i.e. which pairs are involved, using partial correlations.

Available in R as `mctest::omcdiag` and `mctest::imcdiag`.

### C8. Other overall measures (R `mctest` package)

| Measure | Idea |
|---|---|
| **Theil's measure** | `m = R² − Σ(R² − R²₋ⱼ)`. A value near 0 means little collinearity |
| **Red indicator** | A summary based on the correlation matrix; 0 means no collinearity and 1 means perfect collinearity |
| **Leamer's method** | Compares coefficient variances with and without the other predictors |
| **CVIF** | Corrected VIF (see C2) |
| **Wi (Klein's F-test)** | F-test on each auxiliary R² |
| **Gleason–Staelin Q** | An index derived from the eigenvalues |

### C9. Symptoms in a fitted model (informal signs)

- High overall R² and a significant F-test, but few or no individually significant t-tests.
- Coefficients with the wrong sign or an implausible size.
- Coefficients that swing widely when you add or remove a variable or a few observations.
- Very large standard errors and wide confidence intervals.
- Unstable coefficients across bootstrap resamples or cross-validation folds.

### C10. Machine-learning-oriented checks

| Method | Use |
|---|---|
| **Hierarchical clustering on \|r\| or Spearman** | Groups redundant features; keep one per cluster (`scipy.cluster.hierarchy`) |
| **PCA explained variance** | A few components explaining most of the variance indicates redundancy |
| **Permutation importance instability** | Correlated features split importance between them |
| **SHAP interaction values** | Reveal correlated features that substitute for each other |

---

## Part D — Choosing a Method

| Situation | Recommended |
|---|---|
| Linear relationship, roughly normal data | Pearson + t-test / Fisher CI |
| Monotonic relationship, skewed data or outliers | Spearman or Kendall |
| Small n or many ties | Kendall's τ-b |
| Unknown or non-linear relationship | Distance correlation, MI, MIC, Chatterjee's ξ |
| Outliers present | Biweight, percentage bend, skipped correlation |
| Confounders present | Partial correlation |
| Mixed data types | Phi-K, correlation ratio η, polyserial |
| Checking whether data suits PCA or factor analysis | Bartlett's test + KMO |
| Detecting multicollinearity in regression | VIF + condition index + VDP |
| Formal test for multicollinearity | Farrar–Glauber |
| Categorical or polynomial predictors | GVIF |

---

## Part E — Remedies for Multicollinearity

1. **Drop** one of each set of highly correlated features. Choose by VIF, domain knowledge, or correlation with the target.
2. **Combine** features into an index, ratio, or average.
3. **Center the variables** before creating interaction or polynomial terms. This reduces structural collinearity.
4. **Dimensionality reduction:** PCA, PLS (Partial Least Squares), or factor analysis.
5. **Regularization:**
   - Ridge (L2) stabilizes the coefficients.
   - Lasso (L1) selects one feature from a correlated group.
   - Elastic Net keeps correlated groups together.
6. **Collect more data**, which reduces coefficient variance.
7. **Iterative VIF elimination:** remove the highest-VIF feature, recompute, and repeat until every VIF is below the threshold.
8. **Accept it** when the goal is pure **prediction** rather than interpreting coefficients. Multicollinearity does not hurt predictive accuracy on data from the same distribution.

---

## Quick Python Toolkit

```python
import pandas as pd, numpy as np
from scipy import stats
import pingouin as pg
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity, calculate_kmo

num = df.select_dtypes("number").dropna()

# 1. Correlation matrices
pearson  = num.corr("pearson")
spearman = num.corr("spearman")
kendall  = num.corr("kendall")

# 2. Pairwise r with p-values and CIs
pairs = pg.pairwise_corr(num, method="pearson", padjust="fdr_bh")

# 3. Partial correlations of all pairs
partial = num.pcorr()

# 4. Matrix-level tests
chi2, p = calculate_bartlett_sphericity(num)
kmo_per_var, kmo_total = calculate_kmo(num)
det_R = np.linalg.det(pearson)

# 5. VIF
Xc = add_constant(num)
vif = pd.Series([variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])],
                index=num.columns, name="VIF").sort_values(ascending=False)

# 6. Condition number and condition indices
eig = np.linalg.eigvalsh(pearson.values)
cond_number = np.sqrt(eig.max() / eig.min())
cond_index = np.sqrt(eig.max() / eig)

# 7. Farrar–Glauber chi-square
n, p_ = num.shape
fg_chi2 = -(n - 1 - (2 * p_ + 5) / 6) * np.log(det_R)
fg_pval = stats.chi2.sf(fg_chi2, p_ * (p_ - 1) / 2)
```

**Libraries:** `pandas`, `scipy`, `statsmodels`, `pingouin`, `factor_analyzer`, `dcor`, `minepy`, `phik`, `hyppo`, `scikit-learn`. In R: `car`, `mctest`, `olsrr`, `psych`, `Hmisc`.
