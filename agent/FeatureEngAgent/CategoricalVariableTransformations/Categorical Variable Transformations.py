"""
Categorical Variable Transformations (encoders)

| API                          | Output columns per feature | Needs target | Notes                                  |
|------------------------------|----------------------------|--------------|----------------------------------------|
| OneHotEncoding               | k                          | no           | one 0/1 column per category            |
| DummyVariableEncoding        | k-1                        | no           | drops a reference category (for OLS)   |
| OrdinalEncoding              | 1                          | no           | integer by a given/learned order       |
| BinaryEncoding               | ceil(log2(k+1))            | no           | ordinal code written in binary digits  |
| FrequencyEncoding            | 1                          | no           | share (or count) of each category      |
| TargetEncoding               | 1                          | yes          | smoothed mean target, out-of-fold      |
| WOEEncoding                  | 1                          | binary       | ln(%events / %non-events), plus IV     |
| HelmertEncoding              | k-1                        | no           | level vs mean of previous levels       |
| EffectCoding                 | k-1                        | no           | level vs grand mean (sum-to-zero)      |
| PolynomialContrastCoding     | k-1                        | no           | linear/quadratic/... trends (ordinal)  |

Input: a cleaned DataFrame. `columns=None` encodes every object/category/string/bool
column (the target is always excluded).

Every API returns (encoded DataFrame copy, fitted) where `fitted` holds what was
learned. Pass it back to encode new data the same way (fit on train, apply to test):
    train_enc, fitted = OneHotEncoding(train)
    test_enc, _       = OneHotEncoding(test, fitted=fitted)
Categories not seen during fitting get all-zero columns (one-hot / dummy / binary /
contrast), -1 (ordinal), 0 (frequency), the global mean (target) or 0 (WOE).
"""

import numpy as np
import pandas as pd
from patsy.contrasts import Helmert, Poly, Sum
from sklearn.model_selection import KFold, StratifiedKFold


# ---------------------------------------------------------------------- #
# Helpers
# ---------------------------------------------------------------------- #
def _columns(df, columns, target=None):
    if columns is None:
        cols = [c for c in df.columns
                if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c])
                or isinstance(df[c].dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(df[c])]
    else:
        cols = [columns] if isinstance(columns, str) else list(columns)
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"Columns not found: {missing}")
    cols = [c for c in cols if c != target]
    if not cols:
        raise ValueError("No categorical columns to encode.")
    return cols


def _levels(s, order=None):
    """Category levels: given order, pandas category order, or sorted observed values."""
    if order is not None:
        return list(order)
    if isinstance(s.dtype, pd.CategoricalDtype):
        return [c for c in s.cat.categories if c in set(s.dropna())]
    return sorted(s.dropna().unique().tolist(), key=str)


def _warn_nan(df, cols):
    nan_cols = [c for c in cols if df[c].isna().any()]
    if nan_cols:
        print(f"Note: missing values in {nan_cols} are encoded like unseen categories "
              "(clean/impute them first).")


def _unseen(df, cols, fitted_levels):
    for c in cols:
        new = set(df[c].dropna().unique()) - set(fitted_levels[c])
        if new:
            print(f"Note: '{c}' has {len(new)} category(ies) not seen in fitting: "
                  f"{sorted(map(str, new))[:10]}")


def _report(title, df_in, df_out, cols, new_cols):
    print(f"\n=== {title} ===")
    print(f"Encoded columns: {cols}")
    print(f"Shape: {df_in.shape} -> {df_out.shape}")
    for c in cols:
        made = new_cols.get(c, [])
        shown = made if len(made) <= 8 else made[:8] + ["..."]
        print(f"  {c} ({df_in[c].nunique(dropna=True)} categories) -> {len(made)} column(s): {shown}")


def _indicator_encode(df, cols, levels_map, drop_map, prefix_sep, dtype, keep_original):
    out = df.copy()
    new_cols = {}
    for c in cols:
        lv = [l for l in levels_map[c] if l != drop_map.get(c)]
        block = pd.DataFrame({f"{c}{prefix_sep}{l}": (df[c] == l).astype(dtype) for l in lv},
                             index=df.index)
        new_cols[c] = list(block.columns)
        out = pd.concat([out, block], axis=1)
    if not keep_original:
        out = out.drop(columns=cols)
    return out, new_cols


# ---------------------------------------------------------------------- #
# 1. One-Hot Encoding
# ---------------------------------------------------------------------- #
def OneHotEncoding(df, columns=None, prefix_sep="_", dtype=int, keep_original=False,
                   fitted=None):
    """
    k binary columns per feature (one per category).
    Use for tree models / regularized models; for OLS with an intercept use
    DummyVariableEncoding (k-1) to avoid the dummy variable trap.
    """
    if fitted is None:
        cols = _columns(df, columns)
        fitted = {"method": "onehot", "columns": cols,
                  "levels": {c: _levels(df[c]) for c in cols}}
    else:
        cols = fitted["columns"]
        _unseen(df, cols, fitted["levels"])
    _warn_nan(df, cols)
    out, new_cols = _indicator_encode(df, cols, fitted["levels"], {}, prefix_sep, dtype,
                                      keep_original)
    _report("One-Hot Encoding", df, out, cols, new_cols)
    fitted["new_columns"] = new_cols
    return out, fitted


# ---------------------------------------------------------------------- #
# 2. Dummy Variable Encoding
# ---------------------------------------------------------------------- #
def DummyVariableEncoding(df, columns=None, reference="first", prefix_sep="_", dtype=int,
                          keep_original=False, fitted=None):
    """
    k-1 binary columns per feature; the dropped `reference` category is the baseline
    (each coefficient = difference from the reference).

    reference : 'first' (first level in sorted/category order), 'most_frequent',
                or dict {column: reference category}
    """
    if fitted is None:
        cols = _columns(df, columns)
        levels = {c: _levels(df[c]) for c in cols}
        ref = {}
        for c in cols:
            if isinstance(reference, dict) and c in reference:
                ref[c] = reference[c]
            elif reference == "most_frequent":
                ref[c] = df[c].value_counts().idxmax()
            else:
                ref[c] = levels[c][0]
        fitted = {"method": "dummy", "columns": cols, "levels": levels, "reference": ref}
    else:
        cols = fitted["columns"]
        _unseen(df, cols, fitted["levels"])
    _warn_nan(df, cols)
    out, new_cols = _indicator_encode(df, cols, fitted["levels"], fitted["reference"],
                                      prefix_sep, dtype, keep_original)
    _report("Dummy Variable Encoding (k-1)", df, out, cols, new_cols)
    print(f"Reference (dropped) categories: {fitted['reference']}")
    fitted["new_columns"] = new_cols
    return out, fitted


# ---------------------------------------------------------------------- #
# 3. Ordinal Encoding
# ---------------------------------------------------------------------- #
def OrdinalEncoding(df, columns=None, order=None, start=0, suffix="", fitted=None):
    """
    Replace each category with an integer.

    order : dict {column: [lowest, ..., highest]} for truly ordered categories
            (e.g. {"size": ["S", "M", "L", "XL"]}). Columns without an order use
            pandas category order or alphabetical order (arbitrary — a warning is printed).
    suffix : "" replaces the column; e.g. "_ord" adds a new column instead.
    Unseen categories -> -1.
    """
    order = order or {}
    if fitted is None:
        cols = _columns(df, columns)
        mapping, arbitrary = {}, []
        for c in cols:
            lv = _levels(df[c], order.get(c))
            if c not in order and not (isinstance(df[c].dtype, pd.CategoricalDtype)
                                       and df[c].cat.ordered):
                arbitrary.append(c)
            mapping[c] = {l: i + start for i, l in enumerate(lv)}
        fitted = {"method": "ordinal", "columns": cols, "mapping": mapping,
                  "levels": {c: list(m) for c, m in mapping.items()}, "arbitrary": arbitrary}
    else:
        cols = fitted["columns"]
        _unseen(df, cols, fitted["levels"])
    out = df.copy()
    for c in cols:
        out[c + suffix] = df[c].map(fitted["mapping"][c]).fillna(-1).astype(int)
    _report("Ordinal Encoding", df, out, cols, {c: [c + suffix] for c in cols})
    for c in cols:
        print(f"  {c}: {fitted['mapping'][c]}")
    if fitted["arbitrary"]:
        print(f"Warning: no order given for {fitted['arbitrary']} — alphabetical order used; "
              "the numbers imply an order that may not exist.")
    return out, fitted


# ---------------------------------------------------------------------- #
# 4. Binary Encoding
# ---------------------------------------------------------------------- #
def BinaryEncoding(df, columns=None, prefix_sep="_bin", keep_original=False, fitted=None):
    """
    Categories -> ordinal codes 1..k -> binary digits, ceil(log2(k+1)) columns.
    Far fewer columns than one-hot for high-cardinality features. Unseen -> all zeros.
    """
    if fitted is None:
        cols = _columns(df, columns)
        levels = {c: _levels(df[c]) for c in cols}
        fitted = {"method": "binary", "columns": cols, "levels": levels,
                  "codes": {c: {l: i + 1 for i, l in enumerate(lv)} for c, lv in levels.items()},
                  "n_bits": {c: max(1, int(np.ceil(np.log2(len(lv) + 1))))
                             for c, lv in levels.items()}}
    else:
        cols = fitted["columns"]
        _unseen(df, cols, fitted["levels"])
    _warn_nan(df, cols)
    out = df.copy()
    new_cols = {}
    for c in cols:
        code = df[c].map(fitted["codes"][c]).fillna(0).astype(int).to_numpy()
        nb = fitted["n_bits"][c]
        bits = (code[:, None] >> np.arange(nb - 1, -1, -1)) & 1     # most significant bit first
        names = [f"{c}{prefix_sep}{i}" for i in range(nb)]
        out = pd.concat([out, pd.DataFrame(bits, index=df.index, columns=names)], axis=1)
        new_cols[c] = names
    if not keep_original:
        out = out.drop(columns=cols)
    _report("Binary Encoding", df, out, cols, new_cols)
    fitted["new_columns"] = new_cols
    return out, fitted


# ---------------------------------------------------------------------- #
# 5. Frequency Encoding
# ---------------------------------------------------------------------- #
def FrequencyEncoding(df, columns=None, normalize=True, suffix="", fitted=None):
    """
    Replace each category with its share of rows (normalize=True) or its count.
    Different categories with the same frequency get the same value. Unseen -> 0.
    """
    if fitted is None:
        cols = _columns(df, columns)
        fitted = {"method": "frequency", "columns": cols, "normalize": normalize,
                  "mapping": {c: df[c].value_counts(normalize=normalize).to_dict() for c in cols}}
        fitted["levels"] = {c: list(m) for c, m in fitted["mapping"].items()}
    else:
        cols = fitted["columns"]
        _unseen(df, cols, fitted["levels"])
    out = df.copy()
    for c in cols:
        out[c + suffix] = df[c].map(fitted["mapping"][c]).fillna(0).astype(float)
    _report(f"Frequency Encoding ({'share' if fitted['normalize'] else 'count'})", df, out, cols,
            {c: [c + suffix] for c in cols})
    ties = [c for c in cols if len(set(fitted["mapping"][c].values())) < len(fitted["mapping"][c])]
    if ties:
        print(f"Note: {ties} have categories with identical frequencies (same encoded value).")
    return out, fitted


# ---------------------------------------------------------------------- #
# 6. Target Encoding
# ---------------------------------------------------------------------- #
def _smoothed_means(x, y, smoothing, global_mean):
    g = y.groupby(x).agg(["mean", "count"])
    return ((g["count"] * g["mean"] + smoothing * global_mean) / (g["count"] + smoothing)).to_dict()


def TargetEncoding(df, target, columns=None, smoothing=10.0, cv=5, suffix="", random_state=0,
                   fitted=None):
    """
    Replace each category with the smoothed mean of the target:
        enc = (n·mean_category + m·global_mean) / (n + m),   m = smoothing
    Works for a numeric target or a binary (0/1) target.

    Leakage control: when fitting, the training rows are encoded out-of-fold
    (each fold encoded with means from the other folds, `cv` folds). The returned
    `fitted` mapping uses all rows and is what you apply to test data. cv=None disables it.
    Unseen categories -> global mean.
    """
    if fitted is None:
        if target not in df.columns:
            raise ValueError(f"Target '{target}' not found")
        y = pd.to_numeric(df[target], errors="raise").astype(float)
        cols = _columns(df, columns, target)
        gm = float(y.mean())
        fitted = {"method": "target", "columns": cols, "target": target, "global_mean": gm,
                  "smoothing": smoothing,
                  "mapping": {c: _smoothed_means(df[c], y, smoothing, gm) for c in cols}}
        fitted["levels"] = {c: list(m) for c, m in fitted["mapping"].items()}
        out = df.copy()
        if cv:
            binary = y.nunique() == 2
            splitter = (StratifiedKFold(cv, shuffle=True, random_state=random_state) if binary
                        else KFold(cv, shuffle=True, random_state=random_state))
            for c in cols:
                enc = pd.Series(np.nan, index=df.index)
                for tr, va in splitter.split(df, y if binary else None):
                    m = _smoothed_means(df[c].iloc[tr], y.iloc[tr], smoothing,
                                        float(y.iloc[tr].mean()))
                    enc.iloc[va] = df[c].iloc[va].map(m).to_numpy(dtype=float)
                out[c + suffix] = enc.fillna(gm)
        else:
            for c in cols:
                out[c + suffix] = df[c].map(fitted["mapping"][c]).fillna(gm).astype(float)
        how = f"out-of-fold ({cv} folds)" if cv else "in-sample (leakage risk)"
    else:
        cols = fitted["columns"]
        _unseen(df, cols, fitted["levels"])
        out = df.copy()
        for c in cols:
            out[c + suffix] = df[c].map(fitted["mapping"][c]).fillna(fitted["global_mean"])
        how = "applied fitted mapping"
    _report(f"Target Encoding (smoothing={fitted['smoothing']}, {how})", df, out, cols,
            {c: [c + suffix] for c in cols})
    print(f"Global target mean: {fitted['global_mean']:.4f}")
    for c in cols:
        top = sorted(fitted["mapping"][c].items(), key=lambda t: -t[1])[:5]
        print(f"  {c} top categories: " + ", ".join(f"{k}={v:.4f}" for k, v in top))
    return out, fitted


# ---------------------------------------------------------------------- #
# 7. Weight of Evidence (WOE) Encoding
# ---------------------------------------------------------------------- #
def _iv_strength(iv):
    if iv < 0.02:
        return "not predictive"
    if iv < 0.1:
        return "weak"
    if iv < 0.3:
        return "medium"
    if iv < 0.5:
        return "strong"
    return "very strong (check for leakage)"


def WOEEncoding(df, target, columns=None, event=1, adjustment=0.5, suffix="", fitted=None):
    """
    Binary target only. For each category:
        WOE = ln( (events_c / total_events) / (non_events_c / total_non_events) )
    Positive WOE -> higher event rate than average. `adjustment` is added to counts
    to avoid ln(0). Also reports Information Value:
        IV = Σ (%events - %non_events) · WOE
    Unseen categories -> 0 (neutral).
    """
    if fitted is None:
        if target not in df.columns:
            raise ValueError(f"Target '{target}' not found")
        if df[target].nunique(dropna=True) != 2:
            raise ValueError("WOE encoding needs a binary target (exactly 2 classes).")
        if event not in set(df[target].dropna()):
            raise ValueError(f"event={event!r} is not a value of '{target}'")
        y = (df[target] == event).astype(int)
        cols = _columns(df, columns, target)
        mapping, iv, tables = {}, {}, {}
        for c in cols:
            t = pd.crosstab(df[c], y).reindex(columns=[0, 1], fill_value=0)
            ev = (t[1] + adjustment) / (t[1].sum() + adjustment * len(t))
            ne = (t[0] + adjustment) / (t[0].sum() + adjustment * len(t))
            woe = np.log(ev / ne)
            mapping[c] = woe.to_dict()
            iv[c] = float(((ev - ne) * woe).sum())
            tables[c] = pd.DataFrame({"events": t[1], "non_events": t[0], "%events": ev,
                                      "%non_events": ne, "WOE": woe})
        fitted = {"method": "woe", "columns": cols, "target": target, "event": event,
                  "mapping": mapping, "IV": iv, "tables": tables,
                  "levels": {c: list(m) for c, m in mapping.items()}}
    else:
        cols = fitted["columns"]
        _unseen(df, cols, fitted["levels"])
    out = df.copy()
    for c in cols:
        out[c + suffix] = df[c].map(fitted["mapping"][c]).fillna(0.0).astype(float)
    _report(f"Weight of Evidence Encoding (event={fitted['event']!r})", df, out, cols,
            {c: [c + suffix] for c in cols})
    print("\nInformation Value per feature:")
    for c in sorted(cols, key=lambda k: -fitted["IV"][k]):
        print(f"  {c}: IV = {fitted['IV'][c]:.4f} ({_iv_strength(fitted['IV'][c])})")
    for c in cols:
        print(f"\nWOE table: {c}")
        print(fitted["tables"][c].round(4).to_string())
    return out, fitted


# ---------------------------------------------------------------------- #
# 8-10. Contrast codings (Helmert, Effect, Polynomial) — patsy contrast matrices
# ---------------------------------------------------------------------- #
def _contrast_encode(df, columns, order, contrast, name, tag, keep_original, fitted, method):
    order = order or {}
    if fitted is None:
        cols = _columns(df, columns)
        levels, matrices = {}, {}
        for c in cols:
            lv = _levels(df[c], order.get(c))
            if len(lv) < 2:
                raise ValueError(f"'{c}' needs at least 2 categories for {name}.")
            levels[c] = lv
            matrices[c] = pd.DataFrame(contrast.code_without_intercept(lv).matrix, index=lv)
        fitted = {"method": method, "columns": cols, "levels": levels, "matrices": matrices}
    else:
        cols = fitted["columns"]
        _unseen(df, cols, fitted["levels"])
    _warn_nan(df, cols)
    out = df.copy()
    new_cols = {}
    for c in cols:
        M = fitted["matrices"][c]
        names = [f"{c}_{tag}{j + 1}" for j in range(M.shape[1])]
        block = M.reindex(df[c].to_numpy()).fillna(0.0)          # unseen -> zeros
        block.index, block.columns = df.index, names
        out = pd.concat([out, block], axis=1)
        new_cols[c] = names
    if not keep_original:
        out = out.drop(columns=cols)
    _report(name, df, out, cols, new_cols)
    for c in cols:
        M = fitted["matrices"][c].copy()
        M.columns = new_cols[c]
        print(f"\nContrast matrix: {c}")
        print(M.round(4).to_string())
    fitted["new_columns"] = new_cols
    return out, fitted


def HelmertEncoding(df, columns=None, order=None, keep_original=False, fitted=None):
    """
    Helmert coding (k-1 columns): column j compares level j+1 with the mean of the
    previous levels (patsy Helmert, a.k.a. reverse Helmert). Useful for ordered levels.
    order : dict {column: [levels in order]}
    """
    return _contrast_encode(df, columns, order, Helmert(), "Helmert Encoding", "helmert",
                            keep_original, fitted, "helmert")


def EffectCoding(df, columns=None, order=None, keep_original=False, fitted=None):
    """
    Effect (deviation / sum-to-zero) coding (k-1 columns): each level is compared with
    the grand mean; the LAST level is coded -1 in every column.
    order : dict {column: [levels]} — put the level you do not need a coefficient for last.
    """
    return _contrast_encode(df, columns, order, Sum(), "Effect Coding (sum-to-zero)", "effect",
                            keep_original, fitted, "effect")


def PolynomialContrastCoding(df, columns=None, order=None, keep_original=False, fitted=None):
    """
    Orthogonal polynomial contrasts (k-1 columns: linear, quadratic, cubic, ...) for
    ORDERED categories with roughly equal spacing. Pass the order explicitly:
        order={"education": ["HighSchool", "Bachelor", "Master", "PhD"]}
    """
    order = order or {}
    missing_order = [c for c in _columns(df, columns) if c not in order
                     and not (isinstance(df[c].dtype, pd.CategoricalDtype) and df[c].cat.ordered)]
    if fitted is None and missing_order:
        print(f"Warning: no order given for {missing_order} — alphabetical order used; "
              "polynomial contrasts only make sense for truly ordered categories.")
    return _contrast_encode(df, columns, order, Poly(), "Polynomial Contrast Coding", "poly",
                            keep_original, fitted, "polynomial")
