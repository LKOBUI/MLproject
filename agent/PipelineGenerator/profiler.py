"""
Profiler: measures facts and writes them to profile.json. Nothing else.

It never changes the data (Executor), never chooses options (Planner) and never creates
schemas (Combiner). The only rules it applies are the "label" rules of rules.json, which turn
measurements into derived facts such as role, rule_type or is_mcar.

Steps (mapping to Rule.ipynb)                                              Phase   Status
---------------------------------------------------------------------------------------------
P0  Setup: config, thresholds, row_id, quiet tool calls (G1, G6, G9)        1       run_pipeline / rule_engine
P1  Stage 1 data types       -> base.types       (Step 1; R1.2-R1.15)       1       profile_types
P2  Stage 2 duplicates       -> base.duplicates  (Step 2; R2.1-R2.4)        1       profile_duplicates
P3  Stage 3 category labels  -> base.categories  (Step 3; R3.1-R3.3)        1       profile_categories
P4  Stage 4 missing values   -> base.missing     (Step 4; R4.1-R4.10)       1       profile_missing
    Stages 5 and 6 measure nothing; schemas[M].imputation (R6.12) comes in phase 2.
P5  Stage 7 encoding facts   -> schemas[M].encoding          (Step 7)        3       not yet
P6  Stage 8 transformation   -> schemas[M].transformation    (Step 8)        3       not yet
P7  Stage 9 outliers         -> schemas[M-T].outliers_X / _y (Step 9)        3       not yet
P8  Stage 10 multicollinear. -> schemas[M-T].multicollinearity (Step 10)     3       not yet
P9  Stage 11 scaling facts   -> schemas[M-T].scaling          (Step 11)      3       not yet
P10 Completeness check: every fact a WHEN needs exists (G11)                 1       rule_engine.check_fact_coverage

P1-P4 run once on the base dataset (B0 raw, B1, B2, B3). P5-P9 will run once per schema.
"""

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from rule_engine import apply_rules  # noqa: E402

# Chart colours: one series hue and a recessive grey (reference palette of the dataviz guide).
MISSING_COLOR, PRESENT_COLOR = "#257de0", "#d9d9d9"
TEXT_PRIMARY, TEXT_SECONDARY = "#191919", "#666666"


# ---------------------------------------------------------------------- #
# P0 helpers
# ---------------------------------------------------------------------- #
def _measure(ctx, notes, name, *args, **kwargs):
    """Run a diagnostic tool quietly. If it is not READY or fails, return None and add a note (G9)."""
    status = ctx.registry.status(name)
    if status != "READY":
        notes.append(f"{name}: {status} -> fact stored as null (G9)")
        return None
    try:
        return ctx.registry.call(name, *args, **kwargs)
    except Exception as e:  # a tool failure becomes a null fact, not a crash
        notes.append(f"{name} failed: {type(e).__name__}: {e} -> fact stored as null (G9)")
        return None


def _labels(ctx, step):
    """Apply this step's label rules; they may write only profile.json (G2)."""
    apply_rules(ctx.rules, step, "label", ctx.view(), ctx.thresholds,
                writable={"profile"}, target=ctx.target)


def _is_text(s):
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)


def _types(ctx):
    return ctx.store.profile["base"]["types"]["columns"]


def _analysed(ctx, df):
    """Every column except the excluded ones (R2.1, R4.1). row_id is the index, so it is never included."""
    types = _types(ctx)
    return [c for c in df.columns if types[c]["role"] != "exclude"]


def _safe(name):
    return re.sub(r"[^\w.-]", "_", str(name))


# ---------------------------------------------------------------------- #
# P1 - Stage 1: data types (runs on the raw data)
# ---------------------------------------------------------------------- #
def profile_types(df, ctx):
    cfg, target, notes = ctx.cfg, ctx.target, []
    ctx.store.set("profile", "dataset", {"name": cfg["name"], "path": cfg["path"], "target": target,
                                         "n_rows": len(df), "n_columns": df.shape[1]})

    # R1.2: placeholder tokens, counted on the raw values.
    text_cols = [c for c in df.columns if _is_text(df[c])]
    placeholders = {}
    blanked = df
    if text_cols:
        res = _measure(ctx, notes, "UnknownCategoryHandling", df[text_cols],
                       unknown_tokens=cfg.get("placeholder_tokens"))
        if res is not None:
            cleaned, report = res
            blanked = df.copy()
            for col in text_cols:
                blanked[col] = cleaned[col]
            for _, r in report.iterrows():
                if r["placeholder_tokens"]:
                    counts = df[r["column"]].astype(str).value_counts()
                    placeholders[r["column"]] = {t: int(counts.get(t, 0)) for t in r["tokens_found"]}

    # Types are measured with the placeholders blanked, so "?" cannot hide a numeric column.
    report = _measure(ctx, notes, "FeatureTypeIdentification", blanked)
    if report is None:
        raise RuntimeError(f"Step 1 cannot continue: {notes[-1]}")

    sentinels = cfg.get("sentinels") or {}
    ranges = cfg.get("valid_ranges") or {}
    excluded, kept = set(cfg.get("exclude_columns") or []), set(cfg.get("keep_columns") or [])
    ordinal = cfg.get("ordinal_columns") or {}
    n = len(df)
    columns = {}
    for col in df.columns:
        r = report.loc[col]
        raw, s = df[col], blanked[col]
        text = _is_text(raw)
        num_ratio = ctx.registry.call("numeric_parse_ratio", s) if text else 0.0
        dt_ratio = ctx.registry.call("datetime_parse_ratio", s) if text else 0.0

        # R1.3 sentinels and R1.7 ranges are checked on numbers (text is parsed for the check only).
        num = pd.to_numeric(s, errors="coerce") if text else s
        sentinel_counts = {}
        if col in sentinels:
            sentinel_counts = {str(v): int((num == v).sum()) for v in sentinels[col]}
        out_of_range = []
        if col in ranges and pd.api.types.is_numeric_dtype(num):
            lo, hi = ranges[col]
            bad = num.notna() & ((num < lo) | (num > hi))
            out_of_range = [int(i) for i in df.index[bad]]

        found = placeholders.get(col, {})
        n_unique = int(r["n_unique"])
        columns[col] = {
            "dtype": str(raw.dtype),
            "feature_type": r["feature_type"],
            "subtype": r["subtype"],
            "type_reason": r["reason"],
            "n_unique": n_unique,
            "n_non_missing": int(s.notna().sum()),
            "unique_ratio": round(n_unique / n, 4) if n else 0.0,
            "is_text": text,
            "numeric_parse_ratio": round(float(num_ratio), 4),
            "datetime_parse_ratio": round(float(dt_ratio), 4),
            "placeholder_counts": found,
            "placeholder_total": sum(found.values()),
            "placeholder_tokens_found": list(found),
            "sentinel_counts": sentinel_counts,
            "sentinel_total": sum(sentinel_counts.values()),
            "out_of_range_row_ids": out_of_range,
            "is_target": col == target,
            "is_ordered_category": isinstance(raw.dtype, pd.CategoricalDtype) and bool(raw.cat.ordered),
            "config_ordinal": col in ordinal,
            "config_role": "exclude" if col in excluded else "keep" if col in kept else "auto",
            # Labels: defaults here, then the label rules R1.6, R1.8-R1.15 below.
            "role": "target" if col == target else "regressor",
            "rule_type": None,
            "mixed_type": False,
            "exclude_reason": None,
        }
    # Missing % from FeatureTypeIdentification is not stored: its owner is base.missing (G12).
    ctx.store.set("profile", "base.types", {
        "n_rows": n, "n_columns": df.shape[1], "target": target,
        "target_type": None, "has_time_order": False, "time_columns": [],
        "columns": columns, "notes": notes})
    _labels(ctx, 1)


# ---------------------------------------------------------------------- #
# P2 - Stage 2: duplicates (runs on B1)
# ---------------------------------------------------------------------- #
def _groups(frame, mask):
    """Groups of row_ids whose rows are identical in frame, among the rows in mask."""
    if mask is None or not mask.any():
        return []
    h = pd.util.hash_pandas_object(frame[mask], index=False)
    groups = [sorted(int(i) for i in idx) for idx in h.groupby(h).groups.values()]
    return sorted(groups, key=lambda g: g[0])


def profile_duplicates(df, ctx):
    cols = _analysed(ctx, df)
    data = df[cols]
    notes = []

    exact = _measure(ctx, notes, "ExactDuplicateDetection", data)
    exact_mask = exact["mask"] if exact else None
    extra = data.duplicated(keep="first") if exact else None      # the rows KeepFirst would remove

    partial = _measure(ctx, notes, "PartialDuplicateDetection", data)
    partial_groups = None
    if partial is not None:
        partial_groups = []
        if partial["n_new_vs_exact"] > 0:
            # Group the rows the same way the tool compares them (its own normalisation).
            p = ctx.registry.params("PartialDuplicateDetection")
            norm = ctx.registry.module("PartialDuplicateDetection")._normalize(
                data, p["ignore_case"], p["strip_whitespace"], p["round_decimals"])
            exact_any = exact_mask if exact_mask is not None else data.duplicated(keep=False)
            new_only = partial["mask"] & ~exact_any
            partial_groups = [g for g in _groups(norm, partial["mask"]) if new_only.loc[g].any()]

    keys = ctx.cfg.get("duplicate_key_columns") or []
    key_conflicts = None
    if keys:
        frame = df[list(dict.fromkeys(keys + cols))]
        kc = _measure(ctx, notes, "CompositeKeyDuplication", frame, keys)
        if kc is not None:
            key_conflicts = {"key_columns": keys, "n_duplicate_keys": kc["n_duplicate_keys"],
                             "n_conflicting_keys": len(kc["conflicting_keys"]),
                             "conflict_columns": kc["conflict_columns"]}
    else:
        notes.append("No duplicate_key_columns in the config: key conflicts not checked (R2.4)")

    ctx.store.set("profile", "base.duplicates", {
        "columns_compared": cols,
        "n_exact_duplicates": exact["n_duplicates"] if exact else None,
        "exact_groups": _groups(data, exact_mask) if exact else None,
        "extra_copy_row_ids": [int(i) for i in data.index[extra]] if exact else None,
        "n_partial_only": partial["n_new_vs_exact"] if partial else None,
        "partial_groups": partial_groups,
        "key_conflicts": key_conflicts,
        "notes": notes})


# ---------------------------------------------------------------------- #
# P3 - Stage 3: categorical labels (runs on B2)
# ---------------------------------------------------------------------- #
def profile_categories(df, ctx):
    ctx.store.set("profile", "base.categories", {"columns_checked": []})
    _labels(ctx, 3)                                       # R3.1 fills columns_checked
    cols = ctx.store.profile["base"]["categories"]["columns_checked"]
    notes = []
    label_mapping, label_variants, typo_mapping, typo_candidates, counts = {}, {}, {}, {}, {}

    if cols:
        # R3.2: the tool returns a corrected copy and the mappings; only the mappings are kept.
        fixed = df[cols]
        res = _measure(ctx, notes, "LabelInconsistencyCorrection", df[cols])
        if res is not None:
            fixed, mappings = res
            for col, m in mappings.items():
                changed = {str(k): str(v) for k, v in m.items() if k != v}
                if changed:
                    label_mapping[col] = changed
                    groups = {}
                    for old, new in changed.items():
                        groups.setdefault(new, []).append(old)
                    label_variants[col] = groups

        # R3.3: typo candidates, measured after the label fixes.
        res = _measure(ctx, notes, "TypographicalCorrection", fixed,
                       valid_categories=ctx.cfg.get("valid_categories") or None)
        if res is not None:
            for _, r in res[1].iterrows():
                typo_candidates.setdefault(r["column"], []).append(
                    {"label": str(r["original"]), "closest": str(r["corrected"]),
                     "similarity": float(r["similarity"]), "rows": int(r["rows"]), "mode": r["mode"]})
                typo_mapping.setdefault(r["column"], {})[str(r["original"])] = str(r["corrected"])

        # Category counts (which label is more frequent, R3.3); the 50 most frequent per column.
        counts = {c: {str(k): int(v) for k, v in df[c].value_counts().head(50).items()} for c in cols}
    else:
        notes.append("No text categorical columns (R3.1): nothing to check")

    for key, value in (("label_variants", label_variants), ("label_mapping", label_mapping),
                       ("typo_candidates", typo_candidates), ("typo_mapping", typo_mapping),
                       ("category_counts", counts), ("notes", notes)):
        ctx.store.set("profile", f"base.categories.{key}", value)


# ---------------------------------------------------------------------- #
# P4 - Stage 4: missing values (runs on B3, all rows; G3 allows it)
# ---------------------------------------------------------------------- #
def profile_missing(df, ctx):
    types, th, target = _types(ctx), ctx.thresholds, ctx.target
    cols = _analysed(ctx, df)                              # R4.1
    data = df[cols]
    n = len(data)
    notes = []
    plot_dir = ctx.out_dir / "plots" / "step4" / "base"
    res = _measure(ctx, notes, "MissingValueDetection", None, data, out_dir=str(plot_dir))

    # R4.2: counts from the tool's summary (pandas if the tool failed).
    if res is not None:
        counts = res["summary"]["Missing Count"].reindex(cols).astype(int)
    else:
        counts = data.isna().sum()
        notes.append("Missing counts computed with pandas")
    mnar = ctx.cfg.get("mnar_suspected") or {}
    columns = {c: {"missing_count": int(counts[c]), "missing_pct": round(100 * counts[c] / n, 2),
                   "mnar_suspected": mnar.get(c)}                                  # R4.7
               for c in cols if counts[c] > 0}
    rows_any = int(data.isna().any(axis=1).sum())

    # Used by R6.8 in phase 2: which kind of regressor has gaps (the target is never imputed, G4).
    regressors = [c for c in cols if types[c]["role"] == "regressor"]
    numeric_has = any(counts[c] > 0 for c in regressors if types[c]["rule_type"] == "continuous")
    categorical_has = any(counts[c] > 0 for c in regressors
                          if types[c]["rule_type"] in ("nominal", "ordinal", "boolean"))

    # R4.3: pairs that are missing together.
    together = []
    corr = res.get("nullity_corr") if res else None
    if corr is not None:
        names = list(corr.columns)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                v = corr.loc[a, b]
                if pd.notna(v) and v >= th["MISSING_TOGETHER_CORR"]:
                    together.append({"columns": [a, b], "corr": round(float(v), 3)})

    # R4.4: missing patterns (pandas, so the format does not depend on pyampute).
    pattern_counts = data.isna().value_counts()
    top = []
    for key, rows in pattern_counts.head(10).items():
        key = key if isinstance(key, tuple) else (key,)
        top.append({"missing_in": [c for c, m in zip(cols, key) if m], "rows": int(rows)})

    # R4.5: Little's test. is_mcar itself is set by the R4.5 label rules from the p-value.
    mcar = {"test": "Little", "alpha": th["MCAR_ALPHA"], "p_value": None, "note": None}
    if numeric_has:
        r = _measure(ctx, notes, "MCARAssessment", None, data)
        if r:
            mcar["p_value"] = r["p_value"]
        else:
            mcar["note"] = notes[-1] if notes else "MCAR test returned no result"
    else:
        mcar["note"] = "No continuous regressor has missing values: test not needed"

    # R4.8: plots (pies and bar are new code; missingno plots come from the tool when installed).
    plots = {}
    if counts.sum() > 0:
        plots = _missing_plots(counts, n, plot_dir, ctx.store)
    if res is not None:
        plots.update({k: ctx.store.rel(v) for k, v in res["plots"].items()})

    ctx.store.set("profile", "base.missing", {
        "columns_analysed": cols,
        "total_missing_cells": int(counts.sum()),
        "rows_with_missing": rows_any,
        "rows_with_missing_pct": round(100 * rows_any / n, 2) if n else 0.0,
        "columns": columns,
        "numeric_has_missing": numeric_has,
        "categorical_has_missing": categorical_has,
        "target_missing_row_ids": [int(i) for i in df.index[df[target].isna()]],   # R4.10
        "missing_together": together,
        "patterns": {"n_patterns": int(len(pattern_counts)), "top": top},
        "is_mcar": None,
        "mcar": mcar,
        "mar": {"status": "TODO", "note": "R4.6: rule written later"},
        "plots": plots,
        "notes": notes})
    _labels(ctx, 4)


def _missing_plots(counts, n, plot_dir, store):
    """R4.8: a pie chart per column with missing values and one bar chart of missing % for all columns."""
    plot_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"text.color": TEXT_PRIMARY, "axes.labelcolor": TEXT_SECONDARY,
                         "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_PRIMARY})
    pies = {}
    for col in counts.index[counts > 0]:
        m = int(counts[col])
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.pie([m, n - m], colors=[MISSING_COLOR, PRESENT_COLOR], startangle=90, counterclock=False,
               wedgeprops={"edgecolor": "white", "linewidth": 2},
               labels=[f"Missing\n{m} ({100 * m / n:.1f}%)", f"Present\n{n - m} ({100 * (n - m) / n:.1f}%)"])
        ax.set_title(str(col))
        path = plot_dir / f"pie_{_safe(col)}.png"
        fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        pies[str(col)] = store.rel(path)

    pct = (100 * counts / n).sort_values()
    fig, ax = plt.subplots(figsize=(7, max(2.5, 0.32 * len(pct) + 1)))
    ax.barh([str(c) for c in pct.index], pct.values, height=0.7, color=MISSING_COLOR)
    for y, v in enumerate(pct.values):
        if v > 0:
            ax.text(v, y, f" {v:.1f}%", va="center", fontsize=8, color=TEXT_PRIMARY)
    ax.set_xlabel("Missing values (% of rows)")
    ax.set_xlim(0, max(5.0, float(pct.max()) * 1.15))
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("Missing values per column")
    path = plot_dir / "missing_pct_bar.png"
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"pie": pies, "bar": store.rel(path)}
