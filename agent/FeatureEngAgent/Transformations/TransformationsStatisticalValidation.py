"""
Statistical validation of a transformation: before vs after ("Feature transformation Rule.txt",
section 3 Statistical validation and section 7 B/C).

Written for any transformation (it compares two arrays); today it is used for Box-Cox
(scipy.stats.boxcox and the boxcox_llf grid search). Other transformations will reuse it.

A. Distribution validation               Python API                 Priority
   1 Skewness                            scipy.stats.skew()         Mandatory
   2 Kurtosis (Pearson, normal = 3)      scipy.stats.kurtosis(fisher=False)  Mandatory
   3 Shapiro-Wilk                        scipy.stats.shapiro()      Recommended
   4 D'Agostino-Pearson K^2              scipy.stats.normaltest()   Recommended
   5 Anderson-Darling                    scipy.stats.anderson()     Recommended
   6 Jarque-Bera                         scipy.stats.jarque_bera()  Recommended
B. Additional comparison (descriptive, not pass/fail)
   mean np.mean, median np.median, std np.std, variance np.var, IQR scipy.stats.iqr, min/max np.min/np.max

APIs
    distribution_statistics(x)                      -> {skewness, kurtosis, mean, median, std, variance, iqr, minimum, maximum, n}
    normality_tests(x, dagostino_min_n=8)            -> statistics and p-values of the 4 tests, plus notes
    normality_summary(tests, alpha=0.05)             -> one line, e.g. "3 of 4 tests reject normality ..."
    StatisticalValidation(before, after, alpha, dagostino_min_n)
                                                     -> {"before": {...}, "after": {...}, "summary": {...}}
    validation_record(...)                           -> one record with every column of section 7 B
                                                        (one record per dataset version and variable)

Interpretation (section 7 E):
    - p > alpha means fail to reject normality, not proof of normality.
    - Anderson-Darling gives a statistic and critical values / significance levels, not a p-value:
      normality is rejected when the statistic is above the critical value at alpha.
    - D'Agostino-Pearson needs at least 8 values. Shapiro-Wilk p-values are approximate for n > 5000.
    - Normality of a regressor is not an OLS assumption: these are distribution diagnostics.

Validation summary (distribution_validation_result):
    improved      abs(skewness) reduced AND Pearson kurtosis closer to 3
    not_improved  neither reduced
    inconclusive  only one of the two reduced, or a value is missing
"""

import warnings

import numpy as np
from scipy import stats

DISTRIBUTION_TESTS = [
    {"no": 1, "test": "Skewness", "api": "scipy.stats.skew()", "purpose": "Measure distribution asymmetry", "priority": "Mandatory"},
    {"no": 2, "test": "Kurtosis", "api": "scipy.stats.kurtosis()", "purpose": "Measure distribution tail characteristics", "priority": "Mandatory"},
    {"no": 3, "test": "Shapiro-Wilk Test", "api": "scipy.stats.shapiro()", "purpose": "Test normality", "priority": "Recommended"},
    {"no": 4, "test": "D'Agostino-Pearson K^2 Test", "api": "scipy.stats.normaltest()", "purpose": "Test normality using skewness and kurtosis", "priority": "Recommended"},
    {"no": 5, "test": "Anderson-Darling Test", "api": "scipy.stats.anderson()", "purpose": "Evaluate goodness of fit to normal distribution", "priority": "Recommended"},
    {"no": 6, "test": "Jarque-Bera Test", "api": "scipy.stats.jarque_bera()", "purpose": "Test normality based on skewness and kurtosis", "priority": "Recommended"},
]
COMPARISON_METHODS = [
    {"no": 1, "method": "Mean", "api": "np.mean()", "purpose": "Compare central tendency"},
    {"no": 2, "method": "Median", "api": "np.median()", "purpose": "Compare central tendency"},
    {"no": 3, "method": "Standard Deviation", "api": "np.std()", "purpose": "Compare dispersion"},
    {"no": 4, "method": "Interquartile Range", "api": "scipy.stats.iqr()", "purpose": "Compare distribution spread"},
    {"no": 5, "method": "Minimum / Maximum", "api": "np.min(), np.max()", "purpose": "Compare data range"},
]

STAT_KEYS = ["skewness", "kurtosis", "mean", "std", "variance", "iqr", "minimum", "maximum"]
TEST_KEYS = ["shapiro_wilk_statistic", "shapiro_wilk_pvalue", "dagostino_k2_statistic", "dagostino_k2_pvalue",
             "anderson_darling_statistic", "anderson_darling_critical_values",
             "anderson_darling_significance_levels", "jarque_bera_statistic", "jarque_bera_pvalue"]

# Section 7 B: the columns of one record (one per dataset version and variable), in this order.
RECORD_COLUMNS = (
    ["dataset_id", "dataset_variant", "variable_name", "variable_role", "transformation_method",
     "transformation_applied", "lambda_value", "lambda_search_min", "lambda_search_max",
     "lambda_search_step", "max_llf", "transformation_status", "skip_or_failure_reason"]
    + [f"{k}_{w}" for k in STAT_KEYS for w in ("before", "after")]
    + [f"{k}_{w}" for w in ("before", "after") for k in TEST_KEYS]
    + ["absolute_skewness_reduced", "kurtosis_distance_to_3_reduced", "normality_test_summary_before",
       "normality_test_summary_after", "distribution_validation_result", "validation_notes"]
)


def _clean(x):
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x)]


def _f(v):
    return None if v is None or not np.isfinite(v) else float(v)


def distribution_statistics(x):
    """Descriptive statistics. Kurtosis is Pearson (fisher=False): a normal distribution has 3."""
    x = _clean(x)
    if len(x) == 0:
        return {k: None for k in ["n", "median"] + STAT_KEYS}
    constant = np.ptp(x) == 0
    return {
        "n": int(len(x)),
        "skewness": None if constant else _f(stats.skew(x)),
        "kurtosis": None if constant else _f(stats.kurtosis(x, fisher=False)),
        "mean": _f(np.mean(x)), "median": _f(np.median(x)),
        "std": _f(np.std(x)), "variance": _f(np.var(x)),
        "iqr": _f(stats.iqr(x)), "minimum": _f(np.min(x)), "maximum": _f(np.max(x)),
    }


def _anderson(x):
    """Statistic, critical values and significance levels (%). Works with SciPy before and after 1.19."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = stats.anderson(x, dist="norm")
    if hasattr(r, "critical_values"):
        return float(r.statistic), [float(c) for c in r.critical_values], [float(s) for s in r.significance_level]
    with warnings.catch_warnings():                      # SciPy >= 1.19: p-value only
        warnings.simplefilter("ignore")
        r = stats.anderson(x, dist="norm", method="interpolate")
    return float(r.statistic), None, None


def normality_tests(x, dagostino_min_n=8):
    """The four normality tests of section 3 A. A test that cannot run gives None and a note."""
    x = _clean(x)
    out = {k: None for k in TEST_KEYS}
    notes = []
    n = len(x)
    if n < 3 or np.ptp(x) == 0:
        notes.append(f"n={n}{', constant values' if n and np.ptp(x) == 0 else ''}: normality tests not run")
        out["notes"] = notes
        return out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = stats.shapiro(x)
        out["shapiro_wilk_statistic"], out["shapiro_wilk_pvalue"] = _f(r.statistic), _f(r.pvalue)
        if n > 5000:
            notes.append(f"Shapiro-Wilk: n={n} > 5000, the p-value is approximate")
        if n >= dagostino_min_n:
            r = stats.normaltest(x)
            out["dagostino_k2_statistic"], out["dagostino_k2_pvalue"] = _f(r.statistic), _f(r.pvalue)
        else:
            notes.append(f"D'Agostino-Pearson K^2: n={n} < {dagostino_min_n}, not run")
        r = stats.jarque_bera(x)
        out["jarque_bera_statistic"], out["jarque_bera_pvalue"] = _f(r.statistic), _f(r.pvalue)
    (out["anderson_darling_statistic"], out["anderson_darling_critical_values"],
     out["anderson_darling_significance_levels"]) = _anderson(x)
    out["notes"] = notes
    return out


def normality_summary(tests, alpha=0.05):
    """One line: how many of the tests reject normality at alpha, and which."""
    rejected, run = [], []
    for name, key in (("Shapiro-Wilk", "shapiro_wilk_pvalue"), ("D'Agostino K2", "dagostino_k2_pvalue"),
                      ("Jarque-Bera", "jarque_bera_pvalue")):
        p = tests.get(key)
        if p is not None:
            run.append(name)
            if p <= alpha:
                rejected.append(name)
    stat, cv, sl = (tests.get("anderson_darling_statistic"), tests.get("anderson_darling_critical_values"),
                    tests.get("anderson_darling_significance_levels"))
    if stat is not None and cv and sl:
        level = min(range(len(sl)), key=lambda i: abs(sl[i] - 100 * alpha))
        run.append("Anderson-Darling")
        if stat > cv[level]:
            rejected.append("Anderson-Darling")
    if not run:
        return "no normality test could run"
    if rejected:
        return f"{len(rejected)} of {len(run)} tests reject normality at alpha={alpha} ({', '.join(rejected)})"
    return f"0 of {len(run)} tests reject normality at alpha={alpha} (fail to reject; not proof of normality)"


def compare(before, after):
    """Validation summary from the before/after statistics."""
    sb, sa, kb, ka = before.get("skewness"), after.get("skewness"), before.get("kurtosis"), after.get("kurtosis")
    skew_red = None if sb is None or sa is None else bool(abs(sa) < abs(sb))
    kurt_red = None if kb is None or ka is None else bool(abs(ka - 3) < abs(kb - 3))
    if skew_red is True and kurt_red is True:
        result = "improved"
    elif skew_red is False and kurt_red is False:
        result = "not_improved"
    else:
        result = "inconclusive"
    return {"absolute_skewness_reduced": skew_red, "kurtosis_distance_to_3_reduced": kurt_red,
            "distribution_validation_result": result}


def StatisticalValidation(before, after, alpha=0.05, dagostino_min_n=8):
    """
    Before vs after one transformation of one variable (any transformation).
    before, after: arrays (missing values are left out).
    Returns {"before": stats+tests, "after": stats+tests, "summary": {...}, "notes": [...]}.
    """
    b = {**distribution_statistics(before), **normality_tests(before, dagostino_min_n)}
    a = {**distribution_statistics(after), **normality_tests(after, dagostino_min_n)}
    summary = compare(b, a)
    summary["normality_test_summary_before"] = normality_summary(b, alpha)
    summary["normality_test_summary_after"] = normality_summary(a, alpha)
    notes = [f"before: {n}" for n in b.pop("notes")] + [f"after: {n}" for n in a.pop("notes")]
    return {"before": b, "after": a, "summary": summary, "notes": notes}


def validation_record(dataset_id, dataset_variant, variable, role, method, applied, status,
                      reason=None, lambda_value=None, grid=None, max_llf=None,
                      before=None, validation=None, alpha=0.05):
    """
    One record (section 7 B) for one dataset version and one variable.
    - applied: validation is the StatisticalValidation result -> before and after columns filled.
    - not applied: before = distribution_statistics + normality_tests of the original values;
      the after and summary columns stay None (the variable is unchanged in this dataset).
    grid = {"start", "stop", "step"} for boxcox_llf only; max_llf only for boxcox_llf (otherwise None).
    """
    rec = dict.fromkeys(RECORD_COLUMNS)
    rec.update({"dataset_id": dataset_id, "dataset_variant": dataset_variant, "variable_name": variable,
                "variable_role": role, "transformation_method": method if applied else "none",
                "transformation_applied": bool(applied), "lambda_value": lambda_value if applied else None,
                "lambda_search_min": grid["start"] if applied and grid else None,
                "lambda_search_max": grid["stop"] if applied and grid else None,
                "lambda_search_step": grid["step"] if applied and grid else None,
                "max_llf": max_llf if applied else None,
                "transformation_status": status, "skip_or_failure_reason": reason})
    notes = []
    if applied and validation:
        for side in ("before", "after"):
            for k in STAT_KEYS + TEST_KEYS:
                rec[f"{k}_{side}"] = validation[side].get(k)
        rec.update(validation["summary"])
        notes += validation["notes"]
    elif before:
        for k in STAT_KEYS + TEST_KEYS:
            rec[f"{k}_before"] = before.get(k)
        rec["normality_test_summary_before"] = normality_summary(before, alpha)
        notes += [f"before: {n}" for n in before.get("notes", [])]
        notes.append("not transformed in this dataset: after = before")
    rec["validation_notes"] = notes
    return rec
