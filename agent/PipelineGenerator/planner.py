"""
Planner: applies the "choice" rules of rules.json to the facts in profile.json and writes the
choices to planner.json. It never measures (Profiler) and never changes data (Executor).

Each planner.json section records what it chose plus the evidence:
    "rules":      the rule ids that fired, e.g. ["R1.2", "R1.4", "R1.9"]
    "facts_used": the facts those rules read, e.g. ["base.types.columns.*.numeric_parse_ratio"]

Phase 1 sections
    stage 1  data_validation       R1.22 invalid_to_nan {column: {value: {kind, count, row_ids}}} and
                                   R1.23 invalid_data (summary, row_ids of every affected row) from R1.21;
                                   R1.2 R1.3 R1.4 R1.5 R1.7 R1.9 R1.16 (uvr: every regressor's UVR,
                                   band and message; high_uvr: {variable: uvr} for UVR >= CATEGORICAL_UVR,
                                   read by the missing value imputers in step 6)
                                   R1.17 categorical_candidates: regressors with UVR < CATEGORICAL_UVR (0.2).
                                   R1.18 categorical: the categorical regressors you name in the config
                                   (categorical_columns, required; confirm_categorical). Not set -> error.
                                   The UVR only checks the list: a variable you name with UVR >=
                                   CATEGORICAL_UVR -> warning and question (keep it?); never a change.
                                   R1.24-R1.26 numbers only (plan_category_mappings): category_codes
                                   {column: {text: number}} applied in step 1; category_labels
                                   {column: {number: text}} for you only; category_recodes
                                   {column: {number: number}} applied in step 3. Text without a
                                   number -> StringDataError.
    stage 2  duplicates            R2.2 (exact duplicates, target excluded; exact_duplicate_row).
                                   R2.3 partial and R2.4 key duplicates are TODO (kind 'later')
    stage 3  categorical_cleaning  R3.2 R3.3 R3.4
    stage 4  (none: step 4 only measures)
    stage 6  missing_treatment     R6.14 R6.17 R6.20. Planned right after step 4, before the split:
                                   it only lists options (nothing is fitted, G3). Options exist only
                                   when step 4 found missing values. plan_missing_datasets: one dataset
                                   per implemented method (mean, median, mode = 3; KNN is on hold, R6.15:
                                   distance-based, needs scaling; KNNImputerDistanceBasedMissingValueTreatment/),
                                   possible_datasets per option, total_possible_datasets, datasets
                                   M01.. (tool, params, columns, rows_to_fill), missing_row_ids and
                                   missing_sources per column (R6.22: NaN when read, invalid value R1.21,
                                   sentinel, out of range), and skipped (G5: on hold = KNN R6.15,
                                   drop R6.16, MICE and regression R6.21). Nothing missing -> M00.
    stage 5  split                 R5.1-R5.5. The rules choose the method; plan_split then draws the
                                   row_ids. This is the one place the Planner reads data: it needs
                                   the row_ids, the target (stratify) and the time column (sort).
                                   The row_ids go to output/<name>/split_info.pkl; planner.json
                                   split.split_file is the interface (path, keys, sha256), and
                                   load_split(out_dir) reads it back. Every schema uses this one split.
    stage 7  encoding              R7.12-R7.18, planned after the split (options only, nothing is
                                   fitted): the categorical regressors you confirmed, and one
                                   option per READY encoder (onehot only; ordinal and label on hold). TODO encoders
                                   are listed under skipped (G5). plan_encoding adds the categories,
                                   codes, output columns, checks (problems) and notes; the Combiner
                                   copies the section to PipelineSchemas.json unchanged.
    stage 8  transformation        R8.1-R8.14 (plan_transformation), after encoding, on the train rows
                                   of B5 (G3). Continuous numerical regressors and target (R8.2,
                                   R8.3), strictly positive on train rows (R8.4); lambda per
                                   variable with scipy.stats.boxcox (B, R8.5); Box-Cox LLF (R8.6) is
                                   on hold (tools kept, not planned); the B/R/T configuration table
                                   and the datasets T01, T10 (y), T11 (X) (R8.8; T12 X+y on hold,
                                   R8.21); statistical validation records (R8.10, R8.11); the
                                   regression validation plan for the Models agent (R8.12);
                                   distribution plots (R8.13) and the regression diagnostic plot
                                   plan (R8.14). Your rule: these results go in planner.json, so
                                   step 8 is the second place (after the split) where the Planner
                                   reads data and measures. Waits for your R1.18 answer.
    stage 9  outlier_detection     R9.15, R9.16: which multivariate outlier methods the Profiler runs on
                                   the regressors (options per group, READY tools only). TODO and
                                   NEEDS PACKAGE tools are listed under skipped (G5): Gower and
                                   time-series (R9.19).
             residual_analysis     R9.21-R9.26: the plan for the Models agent, one block per model
                                   (today OLS). Residual-based and leverage/influence-based methods,
                                   each with its threshold (name and value from thresholds.json) and
                                   an empty outlier_index, plus the eight diagnostic plots. Nothing
                                   is fitted, measured or drawn here; the Models agent fills the
                                   empty fields and keeps the keys. A rerun from stage 5 or earlier
                                   resets them (G14), because the row_ids may have changed.
    stage 10 multicollinearity     R10.11, R10.12 (plan_multicollinearity): the Pearson Correlation table,
                                   one row per pair of regressors (Variable 1, Variable 2, Pearson
                                   Correlation, P-value), from the values the Profiler measured, and
                                   the pairs above CORR_HIGH. Other methods are on hold (R10.13).
             dimensionality_reduction  placeholder (TODO): PCA, SVD, factor analysis, other methods.

The Combiner (combiner.py) then combines profile.json and planner.json into PipelineSchemas.json:
now data validation, duplicates and the missing_treatment datasets (encoding and later steps to come).
"""

import copy
import hashlib
import json
import math
import os
import pickle
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from categories import (CategoryMappingError, as_number, codes_for, is_number, norm, split_numeric_mapping,
                        string_data_error, unused_keys, value_map)
from rule_engine import RuleError, apply_rules, resolve_value

SPLIT_FILE = "split_info.pkl"      # in output/<name>/, next to planner.json
SPLIT_KEYS = ["train_row_ids", "test_row_ids", "method", "test_size", "random_state",
              "stratify_by", "sort_by", "dataset"]

# Every section starts from these values; the rules fill in what applies.
SECTION_DEFAULTS = {
    1: {"data_validation": {"invalid_data": {}, "invalid_to_nan": {}, "placeholders_to_nan": {},
                            "convert": {}, "sentinels_to_nan": {},
                            "range_to_nan": {}, "exclude": {}, "uvr": {}, "high_uvr": {},
                            "category_codes": {}, "category_recodes": {}, "category_labels": {},
                            "category_notes": []}},
    2: {"duplicates": {"method": "none", "removed_row_ids": [], "partial_flagged": [],
                       "key_conflicts": None}},
    3: {"categorical_cleaning": {"label_fixes": {}, "typo_fixes": {}, "consolidation": {}}},
    5: {"split": {"method": None, "test_size": "$TEST_SIZE", "random_state": "$RANDOM_STATE",
                  "stratify_by": None, "sort_by": None, "removed_missing_target_row_ids": []}},
    6: {"missing_treatment": {"missing_columns": {}, "continuous_columns": [], "missing_row_ids": {},
                              "missing_sources": {}, "options": {},
                              "possible_datasets": {}, "total_possible_datasets": None,
                              "datasets": [], "skipped": {}}},
    7: {"encoding": {"status": "waiting", "columns": [], "column_details": {}, "numeric_regressors_kept": [],
                     "options": {}, "possible_datasets": {}, "skipped": {}}},
    8: {"transformation": {"status": "waiting", "computed_on": {}, "candidates": {}, "train_check": {},
                           "test_check": {}, "problems": [], "eligible": {}, "not_eligible": {}, "options": {},
                           "lambda_naming": {}, "lambdas": {},
                           "failed": {}, "configuration_table": [], "datasets": {}, "on_hold": {},
                           "possible_datasets": {}, "distribution_metrics": {}, "statistical_validation": {},
                           "distribution_plots": {}, "regression_validation": {},
                           "regression_diagnostic_plots": {}, "skipped": {}}},
    9: {"outlier_detection": {"options": {}, "possible_datasets": {}, "skipped": {}},
        "residual_analysis": {
            "status": "TODO: run by the Models agent (needs a fitted model)", "run_by": "Models agent",
            "index": "row_id (original dataset index)",
            "n_p": "n = rows used in the fit; p = estimated parameters including the intercept",
            "how_to_fill": "Fill the empty fields only (outlier_index, threshold_computed, files, n, p, "
                           "dataset_id, fitted_regressors, status); keep every key.",
            "models": {}}},
    10: {"multicollinearity": {
        "Pearson Correlation": {"status": None, "reason": None, "variables": [], "variables_left_out": {},
                                "n_rows": None, "table": [],
                                "decision_rule": {"rule": "abs(r) > threshold: strong correlation; investigate",
                                                  "threshold_name": "CORR_HIGH", "threshold_value": "$CORR_HIGH",
                                                  "threshold_source": "rules/thresholds.json"},
                                "high_correlation_pairs": [], "plots": {}},
        "skipped": {}},
        # Placeholder only: no rule and no code yet.
        "dimensionality_reduction": {
            "status": "TODO", "note": "Not implemented yet: placeholder, nothing is computed.",
            "methods": {"PCA": {"status": "TODO", "result": None},
                        "SVD": {"status": "TODO", "result": None},
                        "Factor analysis": {"status": "TODO", "result": None},
                        "Other suitable methods": {"status": "TODO", "result": None}}}},
}


def plan(stage, ctx, df=None):
    """Write this stage's planner.json sections. df is needed only for stages 5 and 8."""
    for section, defaults in SECTION_DEFAULTS.get(stage, {}).items():
        values = resolve_value(copy.deepcopy(defaults), ctx.thresholds)
        values.update({"rules": [], "facts_used": []})
        ctx.store.set("planner", section, values)
    fired = apply_rules(ctx.rules, stage, "choice", ctx.view(), ctx.thresholds,
                        writable={"planner"}, target=ctx.target)
    if stage == 5:
        plan_split(df, ctx)
    if stage == 6:
        sec = plan_option_counts(ctx, fired, 6, "missing_treatment")
        plan_missing_datasets(ctx, sec)
    if stage == 7:
        sec = plan_option_counts(ctx, fired, 7, "encoding")
        cat = ctx.store.planner["data_validation"].get("categorical", {})
        if cat.get("status") != "confirmed":
            sec["note"] = ("Waiting for your answer on the categorical variables (R1.18): "
                           + cat.get("how_to_answer", "see data_validation.categorical"))
        else:
            plan_encoding(ctx, sec)
    if stage == 8:
        plan_option_counts(ctx, fired, 8, "transformation")
        plan_transformation(df, ctx, fired)
    if stage == 9:
        sec = plan_option_counts(ctx, fired, 9, "outlier_detection")
        del sec["possible_datasets"]                                   # step 9 creates no dataset
        for group, names in sec["options"].items():                    # G5: READY tools only
            sec["options"][group] = [n for n in names if ctx.registry.status(n) == "READY"]
        for group, need in (("numerical_based", "2 continuous regressors"),
                            ("mixed_type", "1 continuous and 1 categorical regressor")):
            if group not in sec["options"]:
                sec["skipped"][group] = f"all methods: needs at least {need}"
    if stage == 10:
        plan_option_counts(ctx, fired, 10, "multicollinearity")
        plan_multicollinearity(ctx)
    return fired


def plan_option_counts(ctx, fired, step, section):
    """possible_datasets per option (the count each rule states) and the skipped tools (G5)."""
    sec = ctx.store.planner[section]
    fired_ids = {f["id"] for f in fired}
    prefix = f"planner:{section}.options."
    for rule in ctx.rules:
        if rule["step"] != step or rule["id"] not in fired_ids or "possible_datasets" not in rule:
            continue
        actions = rule["then"] if isinstance(rule["then"], list) else [rule["then"]]
        for action in actions:
            path = action.get("set", "")
            if path.startswith(prefix):
                sec["possible_datasets"][path[len(prefix):].split(".")[0]] = rule["possible_datasets"]
    for name, entry in ctx.registry.tools.items():
        status = ctx.registry.status(name)
        if entry.get("step") == step and status != "READY":
            sec["skipped"][entry.get("option", name)] = f"{name}: {status}" + (
                f" ({entry['note']})" if entry.get("note") else "")
    return sec


def plan_missing_sources(ctx, sec):
    """
    R6.22: for every regressor in missing_columns, the row_ids to fill (step 4, R4.11) and where
    each missing cell came from (step 1): NaN when read, an invalid value (R1.21), a sentinel
    (R1.3) or an out-of-range value (R1.7). Rows removed in steps 2 (duplicates) are not listed,
    because step 4 measures B3. unexplained = missing in step 4 with no known source (should be []).
    """
    types = ctx.store.profile["base"]["types"]["columns"]
    missing = ctx.store.profile["base"]["missing"].get("columns", {})
    rows, sources = {}, {}
    for col in sec["missing_columns"]:
        ids = missing.get(col, {}).get("missing_row_ids", [])
        keep, t = set(ids), types[col]
        src = {"nan_at_read": [i for i in t.get("nan_row_ids", []) if i in keep],
               "invalid": {v: [i for i in d["row_ids"] if i in keep]
                           for v, d in t.get("invalid_values", {}).items()},
               "sentinel": [i for i in t.get("sentinel_row_ids", []) if i in keep],
               "out_of_range": [i for i in t.get("out_of_range_row_ids", []) if i in keep]}
        src["invalid"] = {v: r for v, r in src["invalid"].items() if r}
        known = set(src["nan_at_read"]) | set(src["sentinel"]) | set(src["out_of_range"]) \
            | {i for r in src["invalid"].values() for i in r}
        src["unexplained"] = [i for i in ids if i not in known]
        rows[col], sources[col] = ids, src
    sec["missing_row_ids"], sec["missing_sources"] = rows, sources
    return rows


def plan_missing_datasets(ctx, sec):
    """
    Step 6: one dataset per implemented method. Detection comes first: the options exist only
    when step 4 found missing values (R6.17 reads base.missing). Each option becomes as
    many datasets as it has variants (simple: mean, median, mode; knn is on hold, R6.15), and
    only when its tool is READY (G5). The count is taken from this list, not typed by hand.
    Nothing is fitted here: the Executor fits each imputer on train rows (G3).
    """
    tool_of = {e["option"]: name for name, e in ctx.registry.tools.items()
               if e.get("step") == 6 and "option" in e}
    for rule in ctx.rules:                                          # on hold inside a rule ("on_hold")
        if rule["step"] == 6:
            sec["skipped"].update(rule.get("on_hold", {}))
    columns = list(sec["continuous_columns"])
    impute = [c for c in columns if c in sec["missing_columns"]]
    rows = plan_missing_sources(ctx, sec)                           # R6.22: row_ids from steps 1 and 4
    datasets, counts = [], {}
    for option, value in sec["options"].items():
        tool = tool_of.get(option)
        status = ctx.registry.status(tool) if tool else "no tool in registry.json"
        if status != "READY":
            sec["skipped"][option] = f"{tool or option}: {status}"
            continue
        variants = value if isinstance(value, list) else [value]
        for v in variants:
            params = dict(v) if isinstance(v, dict) else {"method": v}
            datasets.append({"schema_id": f"M{len(datasets) + 1:02d}", "parent": "base",
                             "option": option, "method": params.get("method", option),
                             "tool": tool, "path": ctx.registry.entry(tool).get("path"),
                             "params": params, "columns": columns, "imputes": impute,
                             "rows_to_fill": {c: len(rows.get(c, [])) for c in impute},
                             "fit_on": "train", "apply_to": "test"})
        counts[option] = len(variants)
    stated = {k: v for k, v in sec["possible_datasets"].items() if k in counts}
    if stated != counts:                                            # the rule text says otherwise
        sec["count_check"] = {"stated_in_rules": sec["possible_datasets"], "implemented": counts}
    sec["possible_datasets"] = counts
    if datasets and not impute:
        sec["note"] = ("Only categorical regressors have missing values; R6.14 treats continuous "
                       "regressors only, so these datasets differ only in name.")
    if not datasets:
        datasets = [{"schema_id": "M00", "parent": "base", "option": "none", "method": "none",
                     "tool": None, "params": {}, "columns": columns, "imputes": []}]
        sec["note"] = ("No continuous regressor has missing values: one dataset, M00 = no treatment (R4.9)."
                       if not sec["options"] else "No READY tool for the options: one dataset, M00.")
    sec["datasets"] = datasets
    sec["total_possible_datasets"] = len(datasets)
    if impute and sec["options"]:
        sec["rows_to_fill_note"] = ("datasets[].rows_to_fill = number of cells per column; the row_ids "
                                    "are missing_treatment.missing_row_ids (the same rows in every dataset)")
    return sec


# ---------------------------------------------------------------------- #
# R1.24-R1.26: numbers only; what each category_mappings entry does
# ---------------------------------------------------------------------- #
def plan_category_mappings(ctx):
    """
    The pipeline works on numbers only. For the regressors and the target:
      R1.24 text column: your {label: number} -> data_validation.category_codes (applied in step 1).
      R1.25 numeric column, {number: label} -> data_validation.category_labels: for you only, never
            applied. {number: number} -> data_validation.category_recodes (applied in step 3, R3.4).
      R1.26 a text column with a label that has no number -> StringDataError, before output/<name>/
            of the last run is changed.
    Excluded columns stay as they are: no step uses them.
    """
    dv = ctx.store.planner["data_validation"]
    columns = ctx.store.profile["base"]["types"]["columns"]
    mappings = ctx.cfg.get("category_mappings") or {}
    where = f"configs/{ctx.cfg['name']}.yaml"
    notes, found = dv["category_notes"], {}
    for col, c in columns.items():
        if c["role"] == "exclude":
            if mappings.get(col):
                notes.append(f"{col}: excluded column, its category_mappings entry is not used")
            elif c["is_text"] and dv["convert"].get(col) is None:
                notes.append(f"{col}: text, but excluded, so no step uses it")
            continue
        vmap = value_map(col, mappings.get(col) or {})
        if c["text_labels"] is None:                                  # numbers (or dates)
            if vmap:
                kind, m = split_numeric_mapping(col, vmap)
                dv["category_labels" if kind == "labels" else "category_recodes"][col] = m
            continue
        bad = {k: v for k, v in vmap.items() if not is_number(v)}
        if bad:
            raise CategoryMappingError(
                f"{where}: category_mappings.{col}: the column is text, so every label needs a number "
                f"(without quotes), not {bad} (R1.24). To treat a label as missing, add it to placeholder_tokens.")
        labels = c["text_labels"]
        codes, unmapped = codes_for(labels, vmap)
        if unmapped:
            found[col] = (labels, codes, unmapped)
            continue
        dv["category_codes"][col] = codes
        missing = {norm(v) for v in c["invalid_values"]}
        for k in unused_keys(labels, vmap):
            notes.append(f"{col}: your label {k!r} " + ("means missing (placeholder_tokens), so it is NaN, not a number"
                                                       if norm(k) in missing else "is not in the data"))
    if found:
        raise string_data_error(where, found)
    if ctx.cfg.get("valid_categories"):
        notes.append("valid_categories is not used: step 1 already turned the labels into numbers")
    for key, rule in (("category_codes", "R1.24"), ("category_labels", "R1.25"), ("category_recodes", "R1.25")):
        if dv[key] and rule not in dv["rules"]:
            dv["rules"].append(rule)
    dv["rules"].append("R1.26")

    for col, codes in dv["category_codes"].items():
        print(f"  text -> number (R1.24) {col}: {_short(codes)}")
    for col, labels in dv["category_labels"].items():
        print(f"  labels for you only (R1.25) {col}: {_short(labels)}; the data keeps the numbers")
    for note in notes:
        print(f"  NOTE (R1.24-R1.26) {note}")


def _short(m, n=12):
    return ", ".join(f"{k} = {v}" for k, v in list(m.items())[:n]) + (f", ... ({len(m)})" if len(m) > n else "")


# ---------------------------------------------------------------------- #
# R1.18: your categorical variables, named in the YAML config
# ---------------------------------------------------------------------- #
class CategoricalConfigError(ValueError):
    """R1.18: categorical_columns in the dataset's YAML config is not set, or is not a list of regressors."""


def _categorical_config_error(where, answer, cand, columns, threshold, uvr_source, columns_label="Regressors"):
    """The R1.18 error for a categorical_columns that is not set or not a list (one message for both checks)."""
    hint = (f"\n  Variables with UVR < {threshold} ({uvr_source}; possibly categorical, R1.17): "
            + (", ".join(f"{c} ({u})" for c, u in cand.items()) or "none")
            + f"\n  {columns_label}: {list(columns)}")
    example = ", ".join(cand) or "variable_1, variable_2"
    if answer is None:
        return CategoricalConfigError(
            f"{where}: categorical_columns is not set (R1.18). Name the categorical regressors "
            f"explicitly, for example\n      categorical_columns: [{example}]\n  or write  "
            f"categorical_columns: []  if the dataset has no categorical regressor." + hint)
    return CategoricalConfigError(
        f"{where}: categorical_columns must be a list of variable names, not {answer!r} (R1.18). "
        f"For example\n      categorical_columns: [{example}]" + hint)


def check_categorical_config(cfg, df, thresholds):
    """
    R1.18, checked on the raw data before anything runs, so output/<name>/ of the last run is not
    cleared by a run that cannot finish: categorical_columns must be a list. The suggestion uses the
    UVR of the raw columns (n_unique / n_rows as in profiler.calculate_unique_ratio, NaN not counted,
    target and exclude_columns left out); step 1 measures the exact UVR.
    """
    answer = cfg.get("categorical_columns")
    if isinstance(answer, list):
        return
    threshold = thresholds["CATEGORICAL_UVR"]
    skip = {cfg["target"], *map(str, cfg.get("exclude_columns") or [])}
    cols = [c for c in df.columns if c not in skip]
    uvr = {c: round(df[c].nunique() / len(df), 4) if len(df) else 0.0 for c in cols}
    cand = {c: u for c, u in uvr.items() if u < threshold}
    raise _categorical_config_error(f"configs/{cfg['name']}.yaml", answer, cand, cols, threshold,
                                    "raw data", "Columns (target and exclude_columns left out)")


def _ask_keep(ask, question):
    """True = keep, False = no, None = no answer possible (input closed)."""
    while True:
        try:
            a = ask(question).strip().lower()
        except EOFError:
            print()
            return None
        if a in ("y", "yes"):
            return True
        if a in ("n", "no"):
            return False
        print("    Please answer y or n.")


def confirm_categorical(ctx, ask=None):
    """
    R1.18 (your rule). The YAML config decides which regressors are categorical:
        categorical_columns: [cylinders, origin]      ([] = the dataset has no categorical regressor)
    Not set (missing or null), a single word such as 'candidates', or a name that is not a regressor
    -> CategoricalConfigError: the run stops with a message that says what to write.

    The UVR (CATEGORICAL_UVR in thresholds.json, 0.2) only checks your list. It never adds, removes or
    changes a variable:
      - You named it, UVR >= CATEGORICAL_UVR (the UVR method says continuous) -> WARNING, and with ask
        (a terminal) the question "Keep it as categorical?":
            yes -> categorical; the lines to save the answer in the config are printed.
            no  -> CategoricalConfigError: correct the config (the only place that defines the list).
        Without ask, or without an answer, your list is used and the warning stays recorded.
        Listed in categorical_high_uvr_confirmed -> already confirmed: no warning, no question.
      - You did not name it, UVR < CATEGORICAL_UVR (R1.17 candidate) -> a NOTE; it is used as a number.
    Text columns are numbers here (your category_mappings, R1.24), so they follow the same list.
    Writes planner.json data_validation.categorical.
    """
    CATEGORICAL_UVR = ctx.thresholds["CATEGORICAL_UVR"]   # thresholds.json: UVR >= this -> numerical
    dv = ctx.store.planner["data_validation"]
    types = ctx.store.profile["base"]["types"]
    regressors = {c: v for c, v in types["columns"].items() if v["role"] == "regressor"}
    cand = dv.get("categorical_candidates", {})
    name = ctx.cfg["name"]
    where = f"configs/{name}.yaml"
    answer = ctx.cfg.get("categorical_columns")
    confirmed_high = [str(c) for c in ctx.cfg.get("categorical_high_uvr_confirmed") or []]
    if "R1.18" not in dv["rules"]:
        dv["rules"].append("R1.18")

    if not isinstance(answer, list):                    # normally caught before the run (check_categorical_config)
        raise _categorical_config_error(where, answer, cand, regressors, CATEGORICAL_UVR, "step 1")
    chosen = list(dict.fromkeys(str(c) for c in answer))
    bad = [c for c in chosen if c not in regressors]
    if bad:
        raise CategoricalConfigError(
            f"{where}: categorical_columns names {bad}, which are not regressors (the target and "
            f"excluded columns cannot be categorical regressors) (R1.18). Regressors: {list(regressors)}")

    out = {"status": "confirmed", "decided_by": "config", "uvr_threshold": CATEGORICAL_UVR,
           "candidates_shown": list(cand), "selected": {}, "high_uvr_confirmed": [],
           "low_uvr_not_selected": {}, "warnings": [], "notes": []}
    dv["categorical"] = out
    if not chosen:
        out["notes"].append("categorical_columns: [] -> you say the dataset has no categorical regressor")
    for c in chosen:
        col = regressors[c]
        uvr = col["unique_ratio"]
        if uvr < CATEGORICAL_UVR:
            continue
        if c in confirmed_high:
            out["high_uvr_confirmed"].append(c)
            out["notes"].append(f"{c}: UVR {uvr} >= {CATEGORICAL_UVR}, confirmed by you "
                                f"(categorical_high_uvr_confirmed) -> categorical, no warning")
            continue
        looks = ("an identifier or free text" if col["text_labels"] is not None else "a continuous variable")
        out["warnings"].append({
            "variable": c, "uvr": uvr, "n_unique": col.get("n_unique"), "n_rows": types.get("n_rows"),
            "answer": "not asked",
            "message": (f"{c} has UVR {uvr} >= {CATEGORICAL_UVR} ({col.get('n_unique')} different values "
                        f"in {types.get('n_rows')} rows): it looks like {looks}, so its classification "
                        f"as categorical may be incorrect. It stays categorical unless you correct "
                        f"categorical_columns in {where}.")})
    for c in confirmed_high:
        if c not in chosen:
            out["notes"].append(f"{c} is in categorical_high_uvr_confirmed but not in categorical_columns: ignored")

    out["selected"] = {c: regressors[c]["unique_ratio"] for c in chosen}
    out["low_uvr_not_selected"] = {c: u for c, u in cand.items() if c not in chosen}
    if out["low_uvr_not_selected"]:
        out["notes"].append(f"UVR < {CATEGORICAL_UVR} but not in categorical_columns: "
                            f"{list(out['low_uvr_not_selected'])} -> not categorical (your config decides)")

    print(f"  categorical variables (R1.18, {where}): {chosen or 'none'}")
    if out["low_uvr_not_selected"]:
        print(f"  NOTE (R1.18): UVR < {CATEGORICAL_UVR}, but not in categorical_columns: "
              + ", ".join(f"{c} ({u})" for c, u in out["low_uvr_not_selected"].items())
              + ".\n    They are used as numbers, as your config says. The UVR is only a suggestion.")
    if out["warnings"]:
        _review_warnings(out, where, CATEGORICAL_UVR, ask)
    return out


def _review_warnings(out, where, threshold, ask):
    """R1.18: print the UVR warnings and, with ask, let you keep each variable or stop the run."""
    print(f"  WARNING (R1.18) {where}: these categorical_columns may be classified incorrectly:")
    for w in out["warnings"]:
        print(f"      {w['variable']:24} UVR {w['uvr']:<7} >= {threshold}   "
              f"({w['n_unique']} different values in {w['n_rows']} rows)")
    print(f"    A categorical variable repeats a few values, so its UVR (n_unique / n_rows) is usually below "
          f"{threshold}.\n"
          f"    As categories they are encoded (one-hot: one column per value), not used as numbers.")

    rejected = []
    if ask is not None:
        for w in out["warnings"]:
            yes = _ask_keep(ask, f"    Keep {w['variable']} as categorical? [y/n]: ")
            if yes is None:
                break
            w["answer"] = "keep" if yes else "do not keep"
            (out["high_uvr_confirmed"] if yes else rejected).append(w["variable"])
    if rejected:
        raise CategoricalConfigError(
            f"you answered that {rejected} should not be categorical (R1.18). The config defines the "
            f"categorical variables, so nothing was changed.\n"
            f"  Remove them from categorical_columns in {where}, then run again.")

    open_ = [w["variable"] for w in out["warnings"] if w["answer"] == "not asked"]
    if open_:
        print(f"    Not confirmed: {open_}. Your config has priority, so they stay categorical for this run.")
    print(f"    To confirm for every run (no warning, no question), write in {where}:\n"
          f"      categorical_high_uvr_confirmed: [{', '.join(out['high_uvr_confirmed'] + open_)}]")


def plan_split(df, ctx):
    """R5.2-R5.5: draw the train and test row_ids with the method the rules chose."""
    sp = ctx.store.planner["split"]
    if sp["method"] not in ("random", "time"):
        raise RuleError("No split rule fired (R5.2 or R5.4): check base.types.has_time_order")
    rows = df.drop(index=sp["removed_missing_target_row_ids"])
    if len(rows) < 2:
        raise RuleError(f"Only {len(rows)} row(s) left: cannot split")

    if sp["method"] == "time":                                         # R5.4
        order = rows.sort_values(sp["sort_by"], kind="stable").index
        n_test = math.ceil(len(order) * sp["test_size"])
        train, test = order[:-n_test], order[-n_test:]
    else:                                                              # R5.2, R5.3
        split = ctx.registry.function("train_test_split")
        ids = rows.index.to_numpy()
        y = rows[sp["stratify_by"]] if sp["stratify_by"] else None
        try:
            train, test = split(ids, test_size=sp["test_size"], random_state=sp["random_state"],
                                shuffle=True, stratify=y)
        except ValueError as e:                                        # a class with < 2 rows
            sp["note"] = f"Stratified split impossible ({e}); used a plain random split"
            sp["stratify_by"] = None
            train, test = split(ids, test_size=sp["test_size"], random_state=sp["random_state"],
                                shuffle=True)

    sp["n_train"], sp["n_test"] = int(len(train)), int(len(test))
    sp["split_file"] = save_split(ctx, sp, train, test)                  # R5.5: row_ids only


def save_split(ctx, sp, train, test):
    """Write the row_ids to split_info.pkl and return the planner.json interface to it."""
    payload = {
        "train_row_ids": np.array(sorted(int(i) for i in train), dtype=np.int64),
        "test_row_ids": np.array(sorted(int(i) for i in test), dtype=np.int64),
        "method": sp["method"], "test_size": sp["test_size"], "random_state": sp["random_state"],
        "stratify_by": sp["stratify_by"], "sort_by": sp["sort_by"], "dataset": ctx.cfg["name"],
    }
    data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    path = ctx.store.dir / SPLIT_FILE
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)                       # a crash never leaves half a file
    return {
        "path": SPLIT_FILE,
        "format": "pickle: dict; train_row_ids and test_row_ids are sorted int64 numpy arrays",
        "keys": SPLIT_KEYS,
        "sha256": hashlib.sha256(data).hexdigest(),
        "load": "from planner import load_split; split = load_split('output/<name>')",
    }


def load_split(out_dir, sp=None):
    """
    The interface to split_info.pkl. Reads planner.json split.split_file, checks that the file is
    the one the Planner wrote (sha256) and that the counts match n_train / n_test, and returns
    the dict (train_row_ids, test_row_ids, method, ...). Use it with df.loc[split["train_row_ids"]].
    sp: the planner.json split section when it is not saved yet (same run, step 8).
    """
    out_dir = Path(out_dir)
    if sp is None:
        sp = json.loads((out_dir / "planner.json").read_text())["split"]
    info = sp.get("split_file")
    if not info:
        raise RuleError(f"{out_dir}/planner.json has no split.split_file: run stage 5 first")
    data = (out_dir / info["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != info["sha256"]:
        raise RuleError(f"{info['path']} does not match planner.json (sha256): rerun stage 5")
    split = pickle.loads(data)                  # safe: checked against the hash the Planner wrote
    if len(split["train_row_ids"]) != sp["n_train"] or len(split["test_row_ids"]) != sp["n_test"]:
        raise RuleError(f"{info['path']}: row counts do not match planner.json")
    return split


# ---------------------------------------------------------------------- #
# Step 7: encoding (R7.18)
# ---------------------------------------------------------------------- #
# What each encoder does with a test category that no train row has.
# onehot drops the first category (drop="first"), so "all 0" is also the reference category.
ON_UNSEEN = {"onehot": "all its columns are 0 (the same as the dropped reference category)",
             "ordinal": "code -1", "label": "raises ValueError"}


def _order_as_numbers(ctx, col, order):
    """Your ordinal_columns order as the numbers in the data: ([numbers], [entries that are no number])."""
    dv = ctx.store.planner["data_validation"]
    names = {norm(k): v for k, v in dv["category_codes"].get(col, {}).items()}
    names.update({norm(label): v for v, label in dv["category_labels"].get(col, {}).items()})
    recode = dv["category_recodes"].get(col, {})
    numbers, unknown = [], []
    for entry in order:
        v = names.get(norm(entry), as_number(entry))
        if v is None:
            unknown.append(entry)
        elif recode.get(v, v) not in numbers:
            numbers.append(recode.get(v, v))
    return numbers, unknown


def _labels_of(codes):
    """{number: your text} from category_codes; texts with the same number are joined."""
    out = {}
    for text, v in codes.items():
        out[v] = f"{out[v]} / {text}" if v in out else text
    return out


def _onehot_categories(cats, params):
    """The categories that get a one-hot column: drop="first" leaves out the first (lowest) one."""
    return cats[1:] if params.get("drop") == "first" else list(cats)


def plan_encoding(ctx, sec):
    """
    R7.18: everything the next agent needs to encode, from the facts in profile.json base.encoding
    (R7.17). Nothing is fitted here (G3). The Combiner copies this section to PipelineSchemas.json
    as it is, so every encoding choice is made here and only here.

        column_details   per column: categories (train rows), the code of each category, your labels, counts
        options          onehot E01 (the only active encoder; ordinal and label are on hold,
                         R7.14/R7.15): tool, params, output columns
        numeric_regressors_kept, identical_options, total_possible_datasets, notes, problems
    """
    dv = ctx.store.planner["data_validation"]
    types = ctx.store.profile["base"]["types"]["columns"]
    facts = ctx.store.profile["base"]["encoding"]
    cols, options, notes, problems = sec["columns"], sec["options"], [], []
    orders = ctx.cfg.get("ordinal_columns") or {}

    details = {}
    for c in cols:
        f, t = facts["columns"][c], types[c]
        cats = f["train_categories"]
        details[c] = {
            "rule_type": t["rule_type"], "uvr": t["unique_ratio"], "categorical_source": t["categorical_source"],
            "categories": cats, "n_categories": len(cats),
            "codes": [{"category": v, "code": i} for i, v in enumerate(cats)],      # ordinal and label
            "labels": dv["category_labels"].get(c) or _labels_of(dv["category_codes"].get(c, {})),
            "test_only_categories": f["test_only_categories"],
            "missing_cells": f["missing_train"] + f["missing_test"]}
        if details[c]["missing_cells"]:
            problems.append(f"{c} has {details[c]['missing_cells']} missing cell(s) that no step treats (step 6 "
                            f"fills continuous columns only); the encoders would see NaN")
        if f["test_only_categories"] and "label" in options:
            problems.append(f"{c}: test rows have categories {f['test_only_categories']} that no train row has; "
                            f"LabelEncoder raises an error for them")
        if c in orders:
            order, unknown = _order_as_numbers(ctx, c, orders[c])
            details[c]["order"] = order
            left = [v for v in cats if v not in order]
            if unknown or left:
                problems.append(f"{c}: ordinal_columns does not match the data (not a category: {unknown}; "
                                f"not in your order: {left})")
            elif order != sorted(order):
                problems.append(f"{c}: your order {order} is not ascending. The encoders number the categories in "
                                f"ascending order, so give the lowest category the lowest number in category_mappings")
    ignored = [c for c in orders if c not in cols]
    if ignored:
        notes.append(f"ordinal_columns {ignored}: not in categorical_columns, so not encoded")

    numeric = [c for c, t in types.items() if t["role"] == "regressor" and c not in cols]
    for i, (name, opt) in enumerate(options.items()):
        encoded = ([f"{c}_{v}" for c in cols for v in _onehot_categories(details[c]["categories"], opt["params"])]
                   if name == "onehot" else list(cols))
        entry = ctx.registry.entry(opt["tool"])
        opt.update({"encoding_id": f"E{i + 1:02d}", "module": entry["module"], "function": entry["function"],
                    "per_column": bool(opt.get("per_column")), "encoded_columns": encoded,
                    "expected_regressor_columns": len(numeric) + len(encoded),
                    "on_unseen_category": ON_UNSEEN.get(name)})

    identical = [n for n in ("ordinal", "label") if n in options]
    identical = identical if len(identical) == 2 else []
    if identical:
        notes.append("ordinal and label give the same codes (ascending categories -> 0..k-1): their datasets are "
                     "identical, so distinct datasets count them once")
    if "onehot" in options:
        params = options["onehot"]["params"]
        if params.get("drop") == "first":
            dropped = {c: details[c]["categories"][0] for c in cols if details[c]["categories"]}
            notes.append(f"onehot drop='first': k-1 columns per variable; the first train category is the reference "
                         f"(all its columns 0) and gets no column: {dropped}. The design matrix keeps full rank "
                         f"with an intercept")
            if params.get("handle_unknown") == "ignore":
                notes.append("onehot handle_unknown='ignore' with drop='first': a test category not seen in train "
                             "is all 0, the same as the reference category (sklearn warns when it happens)")
        else:
            notes.append(f"onehot keeps all k columns (no reference category dropped): with an intercept the design "
                         f"matrix loses {len(cols)} rank (one per encoded variable); plain Linear Regression has no "
                         f"unique coefficients, Ridge/Lasso are fine")
        if params.get("sparse_output", True):
            notes.append("OneHotEncoder returns a sparse matrix by default: convert it to a dense table")
    sec.update({
        "status": "planned" if options else "not_needed",
        "needs": ["data_validation", "duplicates", "categorical_cleaning", "missing_treatment", "split"],
        "fit_on": "train", "apply_to": "test", "n_train": facts["n_train"], "n_test": facts["n_test"],
        "column_details": details, "numeric_regressors_kept": numeric, "identical_options": identical,
        "total_possible_datasets": sum(sec["possible_datasets"].values()) or 1,
        "distinct_datasets": (len(options) - (1 if identical else 0)) or 1,
        "notes": notes, "problems": problems})
    for r in ("R7.17", "R7.18"):
        if r not in sec["rules"]:
            sec["rules"].append(r)
    if not options:
        sec["note"] = "No categorical regressor: one dataset, no encoding."


# ---------------------------------------------------------------------- #
# Step 8: feature transformation (standard Box-Cox B), R8.1-R8.14
# Box-Cox LLF (R8.6) is on hold: its tools stay in FeatureEngAgent/Transformations/Box-Cox/, the
# Planner does not plan it, so planner.json has no LLF method, dataset or field.
# ---------------------------------------------------------------------- #
METHODS = {"boxcox": "Box-Cox (scipy.stats.boxcox)"}
# Record columns that only the LLF method fills; left out of planner.json while it is on hold.
LLF_ONLY_COLUMNS = ("max_llf", "lambda_search_min", "lambda_search_max", "lambda_search_step")
# R8.20: every fitted lambda is named <variable>_lambda (e.g. horsepower_lambda).
LAMBDA_SUFFIX = "_lambda"


def lambda_name(variable):
    return f"{variable}{LAMBDA_SUFFIX}"


# R8.21 (your table): the variants the Planner plans, as (R, T). Box-Cox on X and y together
# (R = 1, T = 1 -> T12) is on hold: the tools work, the dataset is not planned.
VARIANTS = ((1, 0), (0, 1))
ON_HOLD_VARIANTS = {(1, 1): "transformed X + transformed y: ON HOLD (your decision, R8.21). Your table plans "
                            "X only (T11), y only (T10) and none (T01). The tools work (ApplyBoxCoxLambda); "
                            "add (1, 1) to planner.VARIANTS to plan it again."}


def _config_no(b, r, t):
    """Row number of the configuration table of section 7 A with L = 0: 1 + 8B + 2R + T. The
    numbers (and the dataset ids T01, T10, T11; T12 on hold) stay those of your 16-row table."""
    return 1 + 8 * b + 2 * r + t


def _dataset_id(no):
    return f"T{no:02d}"


def configuration_table(eligible_r, eligible_t, available_methods):
    """R8.8: the rows of section 7 A without the Box-Cox LLF column (on hold): B, R, T -> 8 rows,
    with the dataset each valid row gives for this data. R8.21: row 12 (X + y) is on hold."""
    rows = []
    for b in (0, 1):
        for r in (0, 1):
            for t in (0, 1):
                no = _config_no(b, r, t)
                row = {"no": no, "B": b, "R": r, "T": t, "valid": True, "output": None,
                       "dataset_id": None, "available": False, "reason": None}
                if not b and (r or t):
                    row.update(valid=False, output="No transformation method selected")
                elif not r and not t:
                    row.update(output="Original dataset only", dataset_id=_dataset_id(1), available=True)
                    if no != 1:
                        row["reason"] = "same dataset as row 1 (baseline)"
                else:
                    row["output"] = ("Regressors + target transformed" if r and t else
                                     "Regressor-transformed dataset" if r else "Target-transformed dataset")
                    missing = [why for need, ok, why in (
                        (True, "boxcox" in available_methods, "method boxcox not available"),
                        (r, eligible_r, "no eligible continuous regressor"),
                        (t, eligible_t, "no eligible continuous target")) if need and not ok]
                    if (r, t) in ON_HOLD_VARIANTS:
                        missing.insert(0, "ON HOLD (your decision, R8.21)")
                        row["on_hold"] = True
                    if missing:
                        row["reason"] = "; ".join(missing)
                    else:
                        row.update(dataset_id=_dataset_id(no), available=True)
                rows.append(row)
    return rows


def distribution_metrics(records, cands, alpha):
    """
    R8.19: skewness and kurtosis before and after, per variable and method, taken from the
    statistical validation records (the same numbers, nothing is measured again), so the
    Combiner can pass them to every transformation schema.
    """
    first = {}
    for r in records:                                   # skewness/kurtosis before: same in every record
        first.setdefault(r["variable_name"], r)
    out = {"computed_on": "train rows of B5 (missing values left out per column)",
           "skewness": "scipy.stats.skew (normal = 0)", "kurtosis": "scipy.stats.kurtosis(fisher=False), Pearson (normal = 3)",
           "result_rule": "improved = abs(skewness) reduced and kurtosis closer to 3; not_improved = neither; "
                          "inconclusive = only one (R8.11)",
           "source": "transformation.statistical_validation.records (same values)", "alpha": alpha,
           "before": {c: {"role": role, "skewness": first[c]["skewness_before"], "kurtosis": first[c]["kurtosis_before"]}
                      for c, role in cands.items() if c in first},
           "after": {}}
    for r in records:
        if r["transformation_applied"]:
            out["after"].setdefault(r["transformation_method"], {})[r["variable_name"]] = {
                "lambda_name": lambda_name(r["variable_name"]), "lambda": r["lambda_value"],
                "skewness_before": r["skewness_before"], "skewness_after": r["skewness_after"],
                "kurtosis_before": r["kurtosis_before"], "kurtosis_after": r["kurtosis_after"],
                "absolute_skewness_reduced": r["absolute_skewness_reduced"],
                "kurtosis_distance_to_3_reduced": r["kurtosis_distance_to_3_reduced"],
                "distribution_validation_result": r["distribution_validation_result"]}
    return out


def plan_transformation(df, ctx, fired):
    """
    Step 8 on the train rows of B5. Missing values are left out per column, so each lambda is fitted
    on the observed train values only; the same lambdas are used for every missing value dataset
    (R12.19). R8.18: the test rows are checked too. Writes planner.json transformation.
    """
    tr = ctx.store.planner["transformation"]
    th, reg = ctx.thresholds, ctx.registry
    target = ctx.target
    plot_root = ctx.out_dir / "plots" / "step8"
    shutil.rmtree(plot_root, ignore_errors=True)                     # G14: no stale plots

    cat = ctx.store.planner["data_validation"].get("categorical", {})
    if cat.get("status") != "confirmed":                               # R8.2: categorical first
        tr["status"] = "waiting"
        tr["note"] = ("Waiting for your answer on the categorical variables (R1.18): step 8 uses only "
                      "continuous numerical variables. " + cat.get("how_to_answer", ""))
        return tr

    split = load_split(ctx.store.dir, ctx.store.planner["split"])
    train = df.loc[df.index.intersection(split["train_row_ids"])]
    tr["computed_on"] = {"data": "B5", "rows": "train", "n_train": int(len(train)),
                         "split_file": ctx.store.planner["split"]["split_file"]["path"],
                         "missing_values": "left out per column (observed train values only)",
                         "note": "Lambda and statistics use train rows only (R8.9). The same lambdas are "
                                 "used for every missing value dataset M01..: imputed cells never enter the "
                                 "fit (R12.19). The Executor applies them after step 5 (encoding) to the continuous "
                                 "columns of the train and test rows (ApplyBoxCoxLambda); the encoded columns are "
                                 "never transformed. test_check shows the test rows are > 0 (R8.18)."}
    cands = tr["candidates"]
    if not cands:
        tr["status"] = "no_candidates"
        tr["note"] = "No continuous numerical regressor or target (R8.2, R8.3): T01 = original dataset only."
    else:
        tr["train_check"] = reg.call("check_strictly_positive", train, list(cands))
        fired += apply_rules(ctx.rules, 8, "choice", ctx.view(), th, writable={"planner"},
                             target=target, phase="train_check")       # R8.4-R8.6
        # R8.18: the lambdas are applied to the test rows too; Box-Cox needs them > 0 as well.
        test = df.loc[df.index.intersection(split["test_row_ids"])]
        tr["test_check"] = reg.call("check_strictly_positive", test, list(cands))
        tr["problems"] = [f"{c}: test rows have values <= 0 (minimum {tr['test_check'][c]['min']}); "
                          f"ApplyBoxCoxLambda cannot transform them (R8.18)"
                          for c in tr["eligible"] if tr["test_check"][c]["min"] is not None
                          and tr["test_check"][c]["min"] <= 0]
    eligible, options = tr["eligible"], tr["options"]

    # R8.5, R8.7: one lambda per eligible variable, fitted on train rows (Box-Cox LLF, R8.6: on hold).
    tr["lambda_naming"] = {"rule": "<variable>" + LAMBDA_SUFFIX, "suffix": LAMBDA_SUFFIX,
                           "example": lambda_name(next(iter(eligible), "horsepower")),
                           "used_in": ["transformation.lambdas.<method>.<variable>.name",
                                       "transformation.datasets.<id>.lambdas",
                                       "transformation.distribution_metrics.after.<method>.<variable>.lambda_name"],
                           "rule_id": "R8.20"}
    values = {c: pd.to_numeric(train[c], errors="coerce").dropna().to_numpy(dtype=float) for c in cands}
    for method in options:
        tr["lambdas"][method], tr["failed"][method] = {}, {}
        for c in eligible:
            try:
                p = reg.call("BoxCoxAutoLambda", train[[c]], [c])[c]
                tr["lambdas"][method][c] = {"name": lambda_name(c), "lambda": p["lambda"],
                                            "log_likelihood_at_lambda": p["llf_at_lambda"],
                                            "n_fit": p["n_fit"], "lambda_search": "automatic (maximum likelihood)"}
            except Exception as e:                                     # recorded, not a crash
                tr["failed"][method][c] = f"{type(e).__name__}: {e}"

    # R8.8: configuration table and the datasets it gives here.
    def fitted(method, role):
        return [c for c in eligible if eligible[c] == role and c in tr["lambdas"].get(method, {})]

    any_r = any(fitted(m, "regressor") for m in options)
    any_t = any(fitted(m, "target") for m in options)
    tr["configuration_table"] = configuration_table(any_r, any_t, set(options))
    datasets = {_dataset_id(1): {"variant": "original X + original y", "method": "none", "baseline": True,
                                 "config_rows": [1, 9], "regressors_transformed": [],
                                 "target_transformed": False, "lambdas": {}}}
    for method in METHODS:
        if method not in options:
            continue
        regs, tgts = fitted(method, "regressor"), fitted(method, "target")
        for (r, t), why in ON_HOLD_VARIANTS.items():                 # R8.21: listed, not planned
            if (not r or regs) and (not t or tgts):
                tr["on_hold"][_dataset_id(_config_no(1, r, t))] = why
        for r, t in VARIANTS:
            if (r and not regs) or (t and not tgts):
                continue
            cols = (regs if r else []) + (tgts if t else [])
            no = _config_no(1, r, t)
            datasets[_dataset_id(no)] = {
                "variant": f"{'transformed' if r else 'original'} X + {'transformed' if t else 'original'} y",
                "method": method, "baseline": False, "config_rows": [no],
                "regressors_transformed": regs if r else [], "target_transformed": bool(t),
                "lambdas": {lambda_name(c): tr["lambdas"][method][c]["lambda"] for c in cols},      # R8.20
                "fit_on": "train rows", "apply_to_test": "the same lambdas (R8.9)",
                "distribution_plots": f"transformation.distribution_plots.{method}"}
    tr["datasets"] = dict(sorted(datasets.items()))
    counts = {"baseline": 1}
    for method in options:
        counts[method] = sum(1 for d in datasets.values() if d["method"] == method)
    counts["total"] = len(datasets)
    tr["possible_datasets"] = counts

    # R8.10, R8.11: statistical validation, one record per dataset version and variable.
    sv = reg.module("StatisticalValidation")
    alpha, min_n = th["NORMALITY_ALPHA"], th["DAGOSTINO_MIN_N"]
    before = {c: {**sv.distribution_statistics(values[c]), **sv.normality_tests(values[c], min_n)} for c in cands}
    validation, after_values = {}, {}
    for method in options:
        validation[method], after_values[method] = {}, {}
        for c, p in tr["lambdas"][method].items():
            after = reg.call("ApplyBoxCoxLambda", train[[c]], {c: p["lambda"]})[c].dropna().to_numpy(dtype=float)
            after_values[method][c] = after
            validation[method][c] = reg.call("StatisticalValidation", values[c], after)
    records = []
    for did, d in tr["datasets"].items():
        method = d["method"]
        for c, role in cands.items():
            applied = c in d["regressors_transformed"] or (role == "target" and d["target_transformed"])
            if applied:
                p = tr["lambdas"][method][c]
                rec = reg.call("validation_record", did, d["variant"], c, role, method, True, "success",
                               lambda_value=p["lambda"], validation=validation[method][c])
            else:
                if c in tr["not_eligible"]:
                    status, reason = "skipped", tr["not_eligible"][c]
                elif c in tr["failed"].get(method, {}):
                    status, reason = "failed", tr["failed"][method][c]
                elif d["baseline"]:
                    status, reason = "skipped", "baseline dataset: no transformation"
                else:
                    status, reason = "skipped", f"not transformed in this variant ({d['variant']})"
                rec = reg.call("validation_record", did, d["variant"], c, role, method, False, status,
                               reason=reason, before=before[c])
            for k in LLF_ONLY_COLUMNS:                                 # Box-Cox LLF on hold
                rec.pop(k, None)
            records.append(rec)
    tr["statistical_validation"] = {
        "module": "FeatureEngAgent/Transformations/TransformationsStatisticalValidation.py",
        "computed_on": "train rows (missing values left out per column)",
        "alpha": alpha, "kurtosis": "Pearson (scipy.stats.kurtosis(fisher=False)); normal = 3",
        "distribution_tests": sv.DISTRIBUTION_TESTS, "comparison_methods": sv.COMPARISON_METHODS,
        "result_rule": "improved = abs(skewness) reduced and kurtosis closer to 3; not_improved = neither; "
                       "inconclusive = only one, or a value missing (R8.11)",
        "columns": [k for k in sv.RECORD_COLUMNS if k not in LLF_ONLY_COLUMNS], "records": records}
    tr["distribution_metrics"] = distribution_metrics(records, cands, alpha)

    # R8.13: distribution validation plots per method (the transformed columns are the same in every
    # dataset of a method, so one set of plots per method).
    plots_mod = reg.module("DistributionValidationPlots")
    tr["distribution_plots"] = {"module": "FeatureEngAgent/Transformations/TransformationsDistributionValidationPlots.py",
                                "plot_types": plots_mod.DISTRIBUTION_PLOTS,
                                "read_by": "Models agent and LLM reviewer"}
    for method in options:
        pairs = {c: (values[c], after_values[method][c]) for c in after_values[method]}
        if not pairs:
            continue
        lams = {c: tr["lambdas"][method][c]["lambda"] for c in pairs}
        paths = reg.call("DistributionValidationPlots", pairs, str(plot_root / method),
                         label="Box-Cox",
                         lambdas=lams)
        rel = ctx.store.rel
        tr["distribution_plots"][method] = {
            "folder": rel(plot_root / method),
            "variables": {c: {k: rel(v) for k, v in files.items()} for c, files in paths["variables"].items()},
            "skewness_comparison": rel(paths["skewness_comparison"]),
            "kurtosis_comparison": rel(paths["kurtosis_comparison"])}

    if len(datasets) > 1:
        tr["status"] = "planned"
    elif cands:
        tr["status"] = "no_eligible"
        tr["note"] = ("No candidate is strictly positive on the train rows, or no lambda could be fitted "
                      "(R8.4): T01 = original dataset only.")
    return tr


# ---------------------------------------------------------------------- #
# Step 10: multicollinearity (Pearson Correlation), R10.11
# ---------------------------------------------------------------------- #
def plan_multicollinearity(ctx):
    """The Pearson table and the pairs above CORR_HIGH, from the facts in profile base.multicollinearity."""
    facts = ctx.store.profile["base"]["multicollinearity"]
    measured = facts["Pearson Correlation"]
    out = ctx.store.planner["multicollinearity"]["Pearson Correlation"]
    out.update({"variables": list(facts["columns_used"]),
                "variables_left_out": {c: f"UVR {u} < {ctx.thresholds['PEARSON_MIN_UVR']}"
                                       for c, u in facts["columns_left_out"].items()},
                "n_rows": facts["computed_on"]["n_rows_used"], "plots": dict(measured["plots"])})
    if out["status"] != "computed":
        return out
    if measured["pairs"] is None:                                      # the tool failed (G9)
        out.update(status="failed", reason="see notes in profile.json base.multicollinearity")
        return out

    def rounded(v):
        return None if v is None else round(v, 4)

    limit = ctx.thresholds["CORR_HIGH"]
    for p in measured["pairs"]:
        row = {"Variable 1": p["variable_1"], "Variable 2": p["variable_2"],
               "Pearson Correlation": rounded(p["r"]), "P-value": rounded(p["p_value"])}
        out["table"].append(row)
        if p["r"] is not None and abs(p["r"]) > limit:
            out["high_correlation_pairs"].append(dict(row))
    return out
