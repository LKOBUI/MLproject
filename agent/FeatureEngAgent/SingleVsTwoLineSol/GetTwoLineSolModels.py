"""
Single-line vs two-line (separate lines) regression models with indicator variables
(Montgomery, Introduction to Linear Regression Analysis, Ch. 8 — see
https://github.com/LKOBUI/stat_analysis/blob/main/indecator_variable/IndecatorVarible_Notes.ipynb)

Workflow
--------
1. Categorical variables are turned into 0/1 indicator variables with
   DummyVariableEncoding (CategoricalVariableTransformations): k levels -> k-1 dummies,
   the reference level is the baseline.
2. Variables are numbered: continuous first (x1 .. xp), then dummies (xp+1 ..).
3. Two models are built, printed as equations (text + LaTeX), split into one equation
   per category level, and fitted with statsmodels OLS.

APIs
----
GetModelEqations(df, target, ...)
    Model without cross products (parallel lines: common slope, different intercepts)
        y = β0 + β1x1 + β2x2 + ε                    (x2 = tool type A/B)
GetModelsEqatinsCrossProduct(df, target, ...)
    Model with cross products (separate lines: different slopes and intercepts)
        y = β0 + β1x1 + β2x2 + β3x1x2 + ε
CompareSingleVsTwoLineModels(df, target, ...)
    Extra-sum-of-squares F tests: identical lines? common slope?

Cross-product rule
------------------
Every continuous variable is multiplied by every combination of dummies that takes at
most ONE dummy from each categorical variable. Dummies of the same categorical variable
are never multiplied together: they are mutually exclusive (x3·x4 = 0 for every row),
so such a term is always zero and cannot be estimated. With several continuous
variables a δ term (product of all continuous variables and all dummies) is added
when that combination is valid. Coefficients: β for main effects, γ for x1 cross
terms, α for x2, then η, θ, ... and δ for the full product (coef_style="greek"), or
continued β numbering as in the textbook (coef_style="beta").
"""

import importlib.util
import itertools
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

# --- reuse DummyVariableEncoding from CategoricalVariableTransformations ----------
_CVT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "CategoricalVariableTransformations",
                         "Categorical Variable Transformations.py")
_spec = importlib.util.spec_from_file_location("categorical_variable_transformations", _CVT_PATH)
_cvt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cvt)
DummyVariableEncoding = _cvt.DummyVariableEncoding

_GREEK = [("γ", r"\gamma"), ("α", r"\alpha"), ("η", r"\eta"), ("θ", r"\theta"),
          ("κ", r"\kappa"), ("λ", r"\lambda"), ("μ", r"\mu"), ("ν", r"\nu"),
          ("ρ", r"\rho"), ("τ", r"\tau")]
_DELTA = ("δ", r"\delta")
_BETA = ("β", r"\beta")


# ====================================================================== #
# Preparation: variable detection + dummy encoding
# ====================================================================== #
def _prepare(df, target, continuous=None, categorical=None, reference="first", max_levels=10):
    if target not in df.columns:
        raise ValueError(f"Target '{target}' not found")
    if not pd.api.types.is_numeric_dtype(df[target]):
        raise TypeError(f"Target '{target}' must be numeric (continuous).")

    if categorical is None:
        categorical = []
        for c in df.columns:
            if c == target or (continuous and c in continuous):
                continue
            s = df[c]
            if (not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)
                    or isinstance(s.dtype, pd.CategoricalDtype)):
                categorical.append(c)
            elif (s.nunique(dropna=True) <= max_levels
                  and np.all(np.mod(s.dropna(), 1) == 0)):          # integer codes 1,2,3,4
                categorical.append(c)
    else:
        categorical = [categorical] if isinstance(categorical, str) else list(categorical)
    if continuous is None:
        continuous = [c for c in df.select_dtypes("number").columns
                      if c != target and c not in categorical
                      and not pd.api.types.is_bool_dtype(df[c])]
    else:
        continuous = [continuous] if isinstance(continuous, str) else list(continuous)
    if not continuous:
        raise ValueError("No continuous regressor found (pass continuous=[...]).")
    if not categorical:
        raise ValueError("No categorical/indicator variable found (pass categorical=[...]).")

    used = [target] + continuous + categorical
    data = df[used].dropna()
    if len(data) < len(df):
        print(f"Dropped {len(df) - len(data)} row(s) with missing values.")

    print("\n=== Step 1: Dummy Variable Encoding ===")
    enc, fitted = DummyVariableEncoding(data, columns=categorical, reference=reference)

    variables = []          # dicts: symbol, latex, name, kind, source, level
    for c in continuous:
        k = len(variables) + 1
        variables.append({"symbol": f"x{k}", "latex": f"x_{{{k}}}", "name": c,
                          "kind": "continuous", "source": None, "level": None})
    sources = {}
    for c in categorical:
        lv = [l for l in fitted["levels"][c] if l != fitted["reference"][c]]
        sources[c] = {"reference": fitted["reference"][c], "dummies": []}
        for l, col in zip(lv, fitted["new_columns"][c]):
            k = len(variables) + 1
            variables.append({"symbol": f"x{k}", "latex": f"x_{{{k}}}", "name": col,
                              "kind": "dummy", "source": c, "level": l})
            sources[c]["dummies"].append(k - 1)            # index into variables

    vt = pd.DataFrame(variables)[["symbol", "name", "kind", "source", "level"]].astype(object)
    vt["level"] = [v["level"] for v in variables]          # keep original level values
    vt["meaning"] = [f"continuous: {v['name']}" if v["kind"] == "continuous"
                     else f"1 if {v['source']} = {v['level']}, else 0" for v in variables]
    print("\n=== Step 2: Variables in the model ===")
    print(f"Target y = {target}")
    print(vt[["symbol", "name", "meaning"]].to_string(index=False))
    for c, s in sources.items():
        print(f"Reference level of '{c}': {s['reference']!r} (all its dummies = 0)")
    enc = enc[[target] + continuous + [v["name"] for v in variables if v["kind"] == "dummy"]]
    return enc, variables, sources, vt


# ====================================================================== #
# Terms
# ====================================================================== #
def _coef(letter, idx):
    return {"text": f"{letter[0]}{idx}", "latex": f"{letter[1]}_{{{idx}}}"}


def _build_terms(variables, sources, cross, coef_style="greek", max_dummy_order=None,
                 include_full_term=True):
    """List of terms: dict(coef, cont=tuple(var idx), dums=tuple(var idx))."""
    terms = [{"coef": _coef(_BETA, 0), "cont": (), "dums": ()}]
    for i, v in enumerate(variables):
        terms.append({"coef": _coef(_BETA, i + 1),
                      "cont": (i,) if v["kind"] == "continuous" else (),
                      "dums": (i,) if v["kind"] == "dummy" else ()})
    if not cross:
        return terms, []

    cont_idx = [i for i, v in enumerate(variables) if v["kind"] == "continuous"]
    dum_idx = [i for i, v in enumerate(variables) if v["kind"] == "dummy"]
    src_of = {i: variables[i]["source"] for i in dum_idx}
    max_r = len(sources) if max_dummy_order is None else min(max_dummy_order, len(sources))

    valid, skipped = [], []
    for r in range(1, len(dum_idx) + 1):
        for combo in itertools.combinations(dum_idx, r):
            srcs = [src_of[d] for d in combo]
            if len(set(srcs)) < len(srcs):
                skipped.append(combo)            # two levels of the same variable -> always 0
            elif r <= max_r:
                valid.append(combo)

    beta_next = len(variables) + 1
    for n, c in enumerate(cont_idx):
        letter = _GREEK[n % len(_GREEK)]
        for k, combo in enumerate(valid, start=1):
            if coef_style == "beta":
                coef, beta_next = _coef(_BETA, beta_next), beta_next + 1
            else:
                coef = _coef(letter, k)
            terms.append({"coef": coef, "cont": (c,), "dums": combo})

    full = tuple(dum_idx)
    if include_full_term and len(cont_idx) >= 2:
        if len({src_of[d] for d in full}) == len(full):
            coef = _coef(_BETA, beta_next) if coef_style == "beta" else _coef(_DELTA, 1)
            terms.append({"coef": coef, "cont": tuple(cont_idx), "dums": full})
        else:
            skipped.append(tuple(cont_idx) + full)
    return terms, skipped


def _term_symbols(t, variables, latex=False):
    key = "latex" if latex else "symbol"
    return [variables[i][key] for i in t["cont"] + t["dums"]]


def _term_str(t, variables, latex=False):
    syms = _term_symbols(t, variables, latex)
    c = t["coef"]["latex" if latex else "text"]
    if not syms:
        return c
    return c + ("".join(syms) if latex else "·" + "·".join(syms))


def _equation(terms, variables, latex=False, per_line=6):
    parts = [_term_str(t, variables, latex) for t in terms]
    eps = r"\varepsilon" if latex else "ε"
    if not latex:
        return "y = " + " + ".join(parts) + f" + {eps}"
    if len(parts) <= per_line + 1:
        return "y = " + " + ".join(parts) + f" + {eps}"
    lines = [" + ".join(parts[i:i + per_line]) for i in range(0, len(parts), per_line)]
    body = r" \\ &\quad + ".join(lines)
    return r"\begin{aligned} y &= " + body + rf" + {eps} \end{{aligned}}"


def _term_column(t, variables):
    return ":".join(variables[i]["name"] for i in t["cont"] + t["dums"])


# ====================================================================== #
# Group (per category level) equations
# ====================================================================== #
def _groups(sources, variables, max_groups):
    options = []
    for c, s in sources.items():
        opts = [(c, s["reference"], None)] + [(c, variables[d]["level"], d) for d in s["dummies"]]
        options.append(opts)
    combos = list(itertools.product(*options))
    if len(combos) > max_groups:
        print(f"Note: {len(combos)} level combinations — showing the first {max_groups}.")
        combos = combos[:max_groups]
    out = []
    for combo in combos:
        active = {d for _, _, d in combo if d is not None}
        label = ", ".join(f"{c} = {l}" + (" (reference)" if d is None else "")
                          for c, l, d in combo)
        out.append((label, active))
    return out


def _group_monomials(terms, active):
    """{tuple(continuous idx): [term, ...]} for terms whose dummies are all active."""
    mono = {}
    for t in terms:
        if set(t["dums"]) <= active:
            mono.setdefault(t["cont"], []).append(t)
    return dict(sorted(mono.items(), key=lambda kv: (len(kv[0]), kv[0])))


def _group_equation(terms, variables, active, latex=False, estimates=None):
    mono = _group_monomials(terms, active)
    key = "latex" if latex else "text"
    parts = []
    for cont, ts in mono.items():
        xs = [variables[i]["latex" if latex else "symbol"] for i in cont]
        xstr = ("".join(xs) if latex else "·".join(xs))
        if estimates is not None:
            val = sum(estimates.get(t["coef"]["text"], 0.0) for t in ts)
            parts.append((val, xstr))
            continue
        cs = [t["coef"][key] for t in ts]
        cstr = cs[0] if len(cs) == 1 else "(" + " + ".join(cs) + ")"
        parts.append(cstr + ("" if not cont else ("" if latex else "·") + xstr))
    if estimates is not None:
        s = ""
        for n, (val, xstr) in enumerate(parts):
            sign = "-" if val < 0 else "+"
            mag = f"{abs(val):.4g}" + ("" if not xstr else ("" if latex else "·") + xstr)
            s += (f"{'-' if val < 0 else ''}{mag}" if n == 0 else f" {sign} {mag}")
        return "ŷ = " + s if not latex else r"\hat{y} = " + s
    eps = r"\varepsilon" if latex else "ε"
    return "y = " + " + ".join(parts) + f" + {eps}"


# ====================================================================== #
# Fitting
# ====================================================================== #
def _fit(enc, target, terms, variables):
    cols = {}
    for t in terms[1:]:
        names = [variables[i]["name"] for i in t["cont"] + t["dums"]]
        cols[_term_column(t, variables)] = enc[names].prod(axis=1).astype(float)
    X = pd.DataFrame(cols, index=enc.index)
    zero = [c for c in X.columns if (X[c] == 0).all()]
    if zero:
        print(f"Note: {len(zero)} term(s) are zero for every row (combination never occurs "
              f"in the data) and are not estimable: {zero}")
        X = X.drop(columns=zero)
    res = sm.OLS(enc[target].astype(float), sm.add_constant(X, has_constant="add")).fit()
    if np.linalg.matrix_rank(res.model.exog) < res.model.exog.shape[1]:
        print("Warning: design matrix is rank deficient — some coefficients are not unique.")

    est, rows = {}, []
    for t in terms:
        col = "const" if not t["cont"] + t["dums"] else _term_column(t, variables)
        c = t["coef"]["text"]
        if col in res.params.index:
            est[c] = float(res.params[col])
            rows.append({"coef": c, "term": "·".join(_term_symbols(t, variables)) or "1",
                         "column": col, "estimate": res.params[col], "std_err": res.bse[col],
                         "t": res.tvalues[col], "p_value": res.pvalues[col]})
        else:
            est[c] = 0.0
            rows.append({"coef": c, "term": "·".join(_term_symbols(t, variables)),
                         "column": col, "estimate": np.nan, "std_err": np.nan, "t": np.nan,
                         "p_value": np.nan})
    return res, est, pd.DataFrame(rows)


def _plot(enc, target, variables, groups, terms, est, title, path, show):
    cont = [i for i, v in enumerate(variables) if v["kind"] == "continuous"]
    if len(cont) != 1:
        return None
    x = variables[cont[0]]["name"]
    dummies = [i for i, v in enumerate(variables) if v["kind"] == "dummy"]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    colors = plt.cm.tab10.colors
    for g, (label, active) in enumerate(groups):
        mask = np.ones(len(enc), dtype=bool)
        for d in dummies:
            mask &= (enc[variables[d]["name"]] == (1 if d in active else 0)).to_numpy()
        if not mask.any():
            continue
        xs = enc.loc[mask, x]
        ax.scatter(xs, enc.loc[mask, target], s=22, color=colors[g % 10], label=label)
        mono = _group_monomials(terms, active)
        b0 = sum(est.get(t["coef"]["text"], 0.0) for t in mono.get((), []))
        b1 = sum(est.get(t["coef"]["text"], 0.0) for t in mono.get((cont[0],), []))
        grid = np.linspace(xs.min(), xs.max(), 50)
        ax.plot(grid, b0 + b1 * grid, color=colors[g % 10], lw=2)
    ax.set(xlabel=x, ylabel=target, title=title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"Saved plot: {path}")
    if show:
        plt.show()
    plt.close(fig)
    return path


def _run(df, target, cross, continuous, categorical, reference, coef_style, max_dummy_order,
         include_full_term, fit, plot, out_dir, show, max_groups, max_levels):
    enc, variables, sources, vt = _prepare(df, target, continuous, categorical, reference,
                                           max_levels)
    terms, skipped = _build_terms(variables, sources, cross, coef_style, max_dummy_order,
                                  include_full_term)
    title = ("Model WITH cross products (separate lines: different slopes & intercepts)"
             if cross else "Model WITHOUT cross products (parallel lines: common slope)")
    eq_text, eq_latex = _equation(terms, variables), _equation(terms, variables, latex=True)

    print(f"\n=== Step 3: {title} ===")
    print(eq_text)
    if skipped:
        ex = ["·".join(variables[i]["symbol"] for i in s) for s in skipped[:6]]
        print(f"Omitted {len(skipped)} product(s) of dummies from the SAME categorical variable "
              f"(always 0, not estimable), e.g. {ex}")
    print(f"Parameters: {len(terms)}")

    groups = _groups(sources, variables, max_groups)
    print("\n=== Step 4: One equation per category level ===")
    g_rows = []
    for label, active in groups:
        gt = _group_equation(terms, variables, active)
        g_rows.append({"group": label, "equation": gt,
                       "latex": _group_equation(terms, variables, active, latex=True)})
        print(f"  {gt:60s}  ({label})")
    if not cross:
        print("All groups share the same slope(s); only the intercept changes (parallel lines).")
    else:
        print("Each group has its own intercept AND slope(s) (separate lines in one model).")

    out = {"variables": vt, "terms": terms, "equation_text": eq_text, "equation_latex": eq_latex,
           "group_equations": pd.DataFrame(g_rows), "encoded_data": enc,
           "results": None, "coefficients": None, "fitted_group_equations": None}
    if not fit:
        return out

    print("\n=== Step 5: OLS fit (statsmodels) ===")
    res, est, coef_tbl = _fit(enc, target, terms, variables)
    print(coef_tbl.round(4).to_string(index=False))
    print(f"R² = {res.rsquared:.4f}, Adj. R² = {res.rsquared_adj:.4f}, "
          f"F = {res.fvalue:.3f} (p = {res.f_pvalue:.3g}), n = {int(res.nobs)}")
    print("\nFitted equation per category level:")
    f_rows = []
    for label, active in groups:
        fe = _group_equation(terms, variables, active, estimates=est)
        f_rows.append({"group": label, "fitted_equation": fe,
                       "latex": _group_equation(terms, variables, active, latex=True,
                                                estimates=est)})
        print(f"  {fe:50s}  ({label})")
    out.update({"results": res, "coefficients": coef_tbl,
                "fitted_group_equations": pd.DataFrame(f_rows)})
    if plot:
        name = "cross_product_model.png" if cross else "single_line_model.png"
        out["plot"] = _plot(enc, target, variables, groups, terms, est, title,
                            os.path.join(out_dir, name), show)
    return out


# ====================================================================== #
# Public APIs
# ====================================================================== #
def GetModelEqations(df, target, continuous=None, categorical=None, reference="first",
                     fit=True, plot=True, out_dir="single_vs_two_line_plots", show=False,
                     max_groups=50, max_levels=10):
    """
    Model WITHOUT cross products, after Dummy Variable Encoding:
        y = β0 + β1x1 + ... + βpxp + βp+1xp+1 + ... + ε
    Prints the general equation, one equation per category level (common slope,
    different intercepts), the OLS fit and the fitted equation per level.

    Parameters
    ----------
    df : DataFrame
    target : target column (continuous)
    continuous : continuous regressors (default: numeric columns that are not categorical)
    categorical : categorical/indicator columns (default: non-numeric columns and integer
                  columns with ≤ max_levels distinct values, e.g. codes 1,2,3,4)
    reference : baseline level: 'first', 'most_frequent' or {column: level}
    fit / plot : fit OLS / save the scatter + fitted lines plot (one continuous regressor)

    Returns dict: variables, equation_text, equation_latex, group_equations,
                  results (statsmodels), coefficients, fitted_group_equations, encoded_data
    """
    return _run(df, target, False, continuous, categorical, reference, "greek", None, False,
                fit, plot, out_dir, show, max_groups, max_levels)


def GetModelsEqatinsCrossProduct(df, target, continuous=None, categorical=None,
                                 reference="first", coef_style="greek", max_dummy_order=None,
                                 include_full_term=True, fit=True, plot=True,
                                 out_dir="single_vs_two_line_plots", show=False,
                                 max_groups=50, max_levels=10):
    """
    Model WITH cross products (continuous × dummy), after Dummy Variable Encoding:
        y = β0 + β1x1 + β2x2 + β3x1x2 + ε                       (one dummy)
        y = β0 + β1x1 + β2x2 + β3x3 + β4x4 + γ1x1x2 + γ2x1x3 + γ3x1x4 + ε   (4 levels)
    Prints the general equation, one equation per category level (own intercept and
    slope), the OLS fit and the fitted equation per level.

    Extra parameters
    ----------------
    coef_style : 'greek' (γ for x1 terms, α for x2, ..., δ full product) or
                 'beta' (continue β numbering: β5x1x2, β6x1x3, ... as in the textbook)
    max_dummy_order : max number of dummies in one cross product (None = all valid)
    include_full_term : add δ·(all continuous)·(all dummies) when ≥2 continuous variables
                        and the dummies come from different categorical variables
    """
    return _run(df, target, True, continuous, categorical, reference, coef_style,
                max_dummy_order, include_full_term, fit, plot, out_dir, show, max_groups,
                max_levels)


def CompareSingleVsTwoLineModels(df, target, continuous=None, categorical=None,
                                 reference="first", alpha=0.05, max_levels=10):
    """
    Extra-sum-of-squares F tests (nested OLS models):
      Reduced  : y = β0 + β·continuous                         (one line for all groups)
      Parallel : + dummies                                      (GetModelEqations)
      Separate : + dummies + cross products                     (GetModelsEqatinsCrossProduct)

      H0 identical lines : all dummy and cross-product coefficients = 0  (Separate vs Reduced)
      H0 common slope    : all cross-product coefficients = 0           (Separate vs Parallel)
      H0 same intercept  : all dummy coefficients = 0, given common slope (Parallel vs Reduced)
    """
    enc, variables, sources, _ = _prepare(df, target, continuous, categorical, reference,
                                          max_levels)
    y = enc[target].astype(float)
    cont = [v["name"] for v in variables if v["kind"] == "continuous"]
    dums = [v["name"] for v in variables if v["kind"] == "dummy"]
    t_sep, _ = _build_terms(variables, sources, True, include_full_term=False)
    cross_cols = {}
    for t in t_sep:
        if t["cont"] and t["dums"]:
            names = [variables[i]["name"] for i in t["cont"] + t["dums"]]
            cross_cols[_term_column(t, variables)] = enc[names].prod(axis=1).astype(float)
    X_red = sm.add_constant(enc[cont].astype(float))
    X_par = sm.add_constant(enc[cont + dums].astype(float))
    X_sep = pd.concat([X_par, pd.DataFrame(cross_cols, index=enc.index)], axis=1)
    X_sep = X_sep.loc[:, (X_sep != 0).any()]
    m_red, m_par, m_sep = (sm.OLS(y, X).fit() for X in (X_red, X_par, X_sep))

    rows = []
    for name, full, red in [("Identical lines (H0: dummies & cross products = 0)", m_sep, m_red),
                            ("Common slope (H0: cross products = 0)", m_sep, m_par),
                            ("Same intercept given common slope (H0: dummies = 0)", m_par, m_red)]:
        f, p, df_diff = full.compare_f_test(red)
        rows.append({"test": name, "F": f, "df_num": int(df_diff), "df_den": int(full.df_resid),
                     "p_value": p, "decision": "Reject H0" if p < alpha else "Fail to reject H0"})
    tests = pd.DataFrame(rows)
    fits = pd.DataFrame({"R2": [m.rsquared for m in (m_red, m_par, m_sep)],
                         "Adj_R2": [m.rsquared_adj for m in (m_red, m_par, m_sep)],
                         "SS_res": [m.ssr for m in (m_red, m_par, m_sep)],
                         "n_params": [int(m.df_model + 1) for m in (m_red, m_par, m_sep)]},
                        index=["Reduced (one line)", "Parallel lines (no cross product)",
                               "Separate lines (cross product)"])

    print("\n=== Single-line vs two-line models: extra-sum-of-squares tests ===")
    print(fits.round(4).to_string())
    print()
    print(tests.round(4).to_string(index=False))
    same = tests.loc[0, "p_value"] >= alpha
    common = tests.loc[1, "p_value"] >= alpha
    if same:
        concl = "One regression line explains all groups (the indicator variables are not needed)."
    elif common:
        concl = ("Lines differ only in intercept -> use the model WITHOUT cross products "
                 "(parallel lines).")
    else:
        concl = "Slopes differ -> use the model WITH cross products (separate lines)."
    print(f"\nConclusion (alpha={alpha}): {concl}")
    return {"tests": tests, "fits": fits, "models": {"reduced": m_red, "parallel": m_par,
                                                     "separate": m_sep}, "conclusion": concl}


# correctly spelled aliases
GetModelEquations = GetModelEqations
GetModelEquationsCrossProduct = GetModelsEqatinsCrossProduct
