"""
Combiner: combines profile.json (facts) and planner.json (choices) into PipelineSchemas.json,
the file that tells the next agent how to build every dataset from the original file.

It reads the two JSON files only. It never changes data (Executor), never measures (Profiler),
never chooses options (Planner), and it does not change profile.json or planner.json.

Steps combined now (more steps are added later)                       Rules
-------------------------------------------------------------------------------------------
C1  Data validation and type identification (step 1): where the       R12.8
    missing values and the invalid data are (NaN, empty, placeholder,
    special characters, not a number), with row_ids; types; the
    conversions. Shared by every schema.
C2  Duplicate detection (step 2): where the duplicates are, and the    R12.9
    rows removed. Shared by every schema.
C3  Split (step 5): train/test row_ids, so each imputer is fitted on    R12.10
    train rows only (G3). Shared; a reference to split_info.pkl.
C7  Categorical cleaning (step 3): your number -> number mappings        R12.14
    (category_mappings), with CategoryConsolidation. Text labels are
    numbers since step 1 (C1 category_codes), so label and typo fixes
    are empty. Shared by every schema (runs before the split).
C4  Missing value treatment (step 6): one dataset per method the        R12.11
    Planner allows (mean, median, mode). The cells to fill come from
    data validation only (C1); the duplicates step is not needed to
    find them. No missing value in the continuous regressors -> M00.
C8  Encoding (step 7): planner.json encoding, copied unchanged and      R12.15, R12.18
    checked after saving. Every missing value dataset x every encoder
    the Planner allows (onehot only; ordinal, label on hold) for the categorical
    regressors you named (R1.18). Fit on train rows, apply to test.
    No categorical regressor -> E00 = no encoding.
C9  Feature transformation (step 8): planner.json transformation,      R12.19, R12.21
    copied unchanged (statistical_validation.records only referenced)
    and checked after saving. Runs after encoding, on the encoded
    dataset: Box-Cox goes on the continuous regressors and the
    continuous target only; the encoded columns (and every other
    column) pass through untouched. One option per Planner dataset:
    T01 none, T10 Box-Cox on y, T11 Box-Cox on X (T12 X + y on hold,
    R8.21; Box-Cox LLF on hold, R8.6). The planner's lambdas (observed
    train values) are used for every M dataset; nothing is refitted.
    apply_tool ApplyBoxCoxLambda on train and test rows; inverse_tool
    InverseBoxCox when y is transformed. Skewness and kurtosis before
    and after (R12.22): planner transformation.distribution_metrics,
    copied into every transformation step and checked against the
    planner records.
C5  One chain (R12.12, R12.16, R12.20, your table):                     R12.20
      schemas = missing value datasets x encoding options x
                transformation datasets (auto-mpg 3 x 1 x 3 = 9,
                M01-E01-T01 .. M03-E01-T11)
    Total possible datasets = number of schemas (M00 without missing
    values, E00 without categorical regressors, T01 only without an
    eligible variable).
C6  Checks: the data validation locations agree with planner           R12.13, R12.17, R12.21
    missing_treatment.missing_row_ids (step 4); Ndtst = len(schemas);
    the encoding columns are confirmed categorical regressors, never the
    target, with no untreated missing value; the transformed columns are
    continuous, not encoded, treated, with a finite lambda.

Schema ids: M01-E01-T11 = missing value dataset M01 + encoding option E01 + transformation dataset
T11. Steps in the order the Executor runs them: 1 data_validation, 2 duplicates,
3 categorical_cleaning (shared), 4 missing_treatment, 5 encoding (fit on train, apply to test,
split = shared_steps.split), 6 transformation (the fixed lambdas on the continuous columns of
train and test rows; the encoded columns untouched).

Usage (run from agent/PipelineGenerator/):
    python combiner.py output/auto_mpg          # one dataset (after run_pipeline.py)
    python combiner.py --all output/            # every dataset folder
run_pipeline.py also calls combine() after stage 5.
"""

import argparse
import copy
import json
import math
import sys
from pathlib import Path

from json_store import load_json, save_json

SCHEMA_FILE = "PipelineSchemas.json"
STEPS_INCLUDED = ["data_validation", "duplicates", "categorical_cleaning", "missing_treatment", "encoding",
                  "transformation"]
STEPS_LATER = ["outliers", "multicollinearity", "scaling"]
RECORDS_REF = "planner.json#transformation.statistical_validation.records"


class CombinerError(Exception):
    pass


def _need(doc, path, name):
    """Value at a dotted path, or a clear error naming the missing section."""
    node = doc
    for p in path.split("."):
        if not isinstance(node, dict) or p not in node:
            raise CombinerError(f"{name} has no '{path}': run run_pipeline.py first (stages 1-5)")
        node = node[p]
    return node


# ---------------------------------------------------------------------- #
# C1 Data validation and type identification
# ---------------------------------------------------------------------- #
def data_validation_step(profile, planner):
    types = _need(profile, "base.types", "profile.json")
    dv = _need(planner, "data_validation", "planner.json")
    columns = {}
    for col, t in types["columns"].items():
        columns[col] = {"type": t["feature_type"], "rule_type": t["rule_type"], "role": t["role"],
                        "kind_of_column": t.get("kind_of_column"),
                        "valid": not (t.get("nan_total") or t.get("invalid_total")
                                      or t.get("sentinel_total") or t.get("out_of_range_row_ids"))}
    inv = types.get("invalid_data", {})
    return {
        "source": "planner.json#data_validation (choices), profile.json#base.types (facts)",
        "executor": "executor.apply_stage1",
        "invalid_data": {"n_nan_cells": inv.get("n_nan_cells", 0),
                         "n_invalid_cells": inv.get("n_invalid_cells", 0),
                         "n_rows": inv.get("n_rows", 0),
                         "columns": inv.get("columns", {})},
        "invalid_to_nan": {col: {v: d["row_ids"] for v, d in vals.items()}
                           for col, vals in dv.get("invalid_to_nan", {}).items()},
        "nan_at_read": {col: t["nan_row_ids"] for col, t in types["columns"].items() if t.get("nan_row_ids")},
        "placeholders_to_nan": dv.get("placeholders_to_nan", {}),
        "sentinels_to_nan": dv.get("sentinels_to_nan", {}),
        "range_to_nan": dv.get("range_to_nan", {}),
        "convert": dv.get("convert", {}),
        "category_codes": dv.get("category_codes", {}),        # R1.24: text -> number, applied in step 1
        "category_labels": dv.get("category_labels", {}),      # R1.25: for the user only, never applied
        "exclude": dv.get("exclude", {}),
        "columns": columns,
        "rules": dv.get("rules", []),
    }


def missing_locations(profile, col):
    """Where column col is missing, from data validation only (step 1 facts, complete dataset)."""
    t = profile["base"]["types"]["columns"][col]
    by_source = {"nan_at_read": t.get("nan_row_ids", []),
                 "invalid": {v: d["row_ids"] for v, d in t.get("invalid_values", {}).items()},
                 "sentinel": t.get("sentinel_row_ids", []),
                 "out_of_range": t.get("out_of_range_row_ids", [])}
    ids = set(by_source["nan_at_read"]) | set(by_source["sentinel"]) | set(by_source["out_of_range"])
    ids |= {i for r in by_source["invalid"].values() for i in r}
    return sorted(ids), by_source


# ---------------------------------------------------------------------- #
# C2 Duplicates, C3 split
# ---------------------------------------------------------------------- #
def duplicates_step(profile, planner):
    dup = _need(planner, "duplicates", "planner.json")
    facts = profile["base"].get("duplicates", {})
    return {
        "source": "planner.json#duplicates (choices), profile.json#base.duplicates (facts)",
        "executor": "executor.apply_stage2",
        "method": dup.get("method"),
        "n_exact_duplicates": facts.get("n_exact_duplicates"),
        "exact_groups": facts.get("exact_groups"),
        "removed_row_ids": dup.get("removed_row_ids", []),
        "n_removed": len(dup.get("removed_row_ids", [])),
        "rules": dup.get("rules", []),
    }


def split_step(planner):
    sp = _need(planner, "split", "planner.json")
    return {"source": "planner.json#split", "method": sp.get("method"),
            "n_train": sp.get("n_train"), "n_test": sp.get("n_test"),
            "removed_missing_target_row_ids": sp.get("removed_missing_target_row_ids", []),
            "split_file": sp.get("split_file"),
            "use": "fit every imputer on train rows, apply it to test rows (G3)"}


# ---------------------------------------------------------------------- #
# C7 Categorical cleaning (step 3)
# ---------------------------------------------------------------------- #
def categorical_cleaning_step(profile, planner):
    """R12.14: the step 3 mappings, in the order executor.apply_stage3 applies them."""
    cc = _need(planner, "categorical_cleaning", "planner.json")
    facts = profile["base"].get("categories", {})
    order = [("label_fixes", False, "R3.2"), ("typo_fixes", False, "R3.3"), ("consolidation", True, "R3.4")]
    apply = [{"order": i + 1, "mapping": key, "rule": rule, "tool": "CategoryConsolidation",
              "path": "CategoricalDataCleaning/CategoryConsolidation.py", "function": "CategoryConsolidation",
              "params": {"case_insensitive": ci}, "columns": cc.get(key) or {}}
             for i, (key, ci, rule) in enumerate([o for o in order if cc.get(o[0])])]
    changed = sorted({c for a in apply for c in a["columns"]})
    return {
        "source": "planner.json#categorical_cleaning (choices), profile.json#base.categories (facts)",
        "executor": "executor.apply_stage3",
        "changes_data": bool(apply),
        "apply": apply,
        "columns_changed": changed,
        "note": ("Mapping keys are text in JSON (e.g. \"1\"); CategoryConsolidation with case_insensitive=True "
                 "compares str(value), so numeric codes such as 1 still match." if any(a["params"]["case_insensitive"]
                                                                                    for a in apply) else None),
        "columns_checked": facts.get("columns_checked", []),
        "rules": cc.get("rules", []),
    }


# ---------------------------------------------------------------------- #
# C8 Encoding (step 7)
# ---------------------------------------------------------------------- #
def encoding_step(profile, planner):
    """R12.15: the encoding plan, copied from planner.json as it is. R12.17: the checks against the
    facts. Every encoding choice is made in planner.plan_encoding (R7.18), none here."""
    _need(planner, "encoding.column_details", "planner.json")          # older runs have no full plan
    enc = copy.deepcopy(planner["encoding"])
    cat = planner.get("data_validation", {}).get("categorical", {})
    types = profile["base"]["types"]
    problems = [f"encoding: {p}" for p in enc.get("problems", [])]
    for c in enc["columns"]:
        t = types["columns"][c]
        if c == types.get("target"):
            problems.append(f"encoding: {c} is the target (never encoded, R7.12)")
        if t["role"] != "regressor" or t["rule_type"] not in ("nominal", "ordinal", "boolean"):
            problems.append(f"encoding: {c} is not a categorical regressor ({t['role']}, {t['rule_type']})")
        if c not in (cat.get("selected") or {}):
            problems.append(f"encoding: {c} is not in data_validation.categorical.selected (R1.18)")
    if cat.get("status") != "confirmed":
        problems.append(f"encoding: categorical status is {cat.get('status')!r}, not confirmed (R1.18)")
    regressors = {c for c, t in types["columns"].items() if t["role"] == "regressor"}
    if regressors != set(enc["columns"]) | set(enc["numeric_regressors_kept"]):
        problems.append("encoding: the encoded and the kept columns are not all the regressors")
    return enc, problems


def check_encoding_copy(out_dir):
    """R12.18: after saving, the encoding section of PipelineSchemas.json equals planner.json's."""
    if load_json(out_dir / SCHEMA_FILE)["encoding"] != load_json(out_dir / "planner.json")["encoding"]:
        raise CombinerError(f"{out_dir}/{SCHEMA_FILE}: encoding differs from planner.json encoding (R12.18)")


# ---------------------------------------------------------------------- #
# C9 Feature transformation (step 8)
# ---------------------------------------------------------------------- #
def _transformation_copy(planner_tr):
    """planner.json transformation as PipelineSchemas.json holds it: unchanged, except the
    statistical validation records (read by the Models agent from planner.json)."""
    tr = copy.deepcopy(planner_tr)
    sv = tr.get("statistical_validation") or {}
    if "records" in sv:
        sv["records"] = {"ref": RECORDS_REF, "n_records": len(sv["records"])}
    return tr


def lambda_key(tr, variable):
    """R8.20: the name of a variable's lambda, <variable>_lambda (suffix from planner lambda_naming)."""
    return variable + (tr.get("lambda_naming") or {}).get("suffix", "")


def transformation_step(profile, planner, encoding, not_treated):
    """R12.19: the transformation plan, copied from planner.json. R12.21: the checks against the
    facts. Every transformation choice and every lambda comes from planner.plan_transformation."""
    _need(planner, "transformation.datasets", "planner.json")
    tr = _transformation_copy(planner["transformation"])
    types = profile["base"]["types"]
    problems = [f"transformation: {p}" for p in tr.get("problems", [])]
    if tr.get("datasets") and not (tr.get("lambda_naming") or {}).get("suffix"):
        problems.append("transformation: planner.json has no lambda_naming (R8.20): rerun run_pipeline.py")
    if tr.get("status") not in ("planned", "no_candidates", "no_eligible"):
        problems.append(f"transformation: status is {tr.get('status')!r} (R8.2: categorical answer first)")
    for did, d in tr["datasets"].items():
        if d.get("baseline"):
            continue
        opt = tr["options"].get(d["method"], {})
        if not opt.get("apply_tool"):
            problems.append(f"transformation: option {d['method']} names no apply_tool (rerun run_pipeline.py, R8.5/R8.6)")
        cols = d["regressors_transformed"] + ([types["target"]] if d["target_transformed"] else [])
        for c in cols:
            t = types["columns"][c]
            ok_reg = t["role"] == "regressor" and t["rule_type"] == "continuous"
            ok_tgt = t["role"] == "target" and types.get("target_type") == "continuous"
            if not (ok_reg or ok_tgt):
                problems.append(f"transformation {did}: {c} is not a continuous regressor or target ({t['role']}, {t['rule_type']})")
            if c in encoding["columns"]:
                problems.append(f"transformation {did}: {c} is also encoded (step 7)")
            if c in not_treated:
                problems.append(f"transformation {did}: {c} has missing cells that no step treats ({not_treated[c]})")
            lam = d["lambdas"].get(lambda_key(tr, c))
            if not isinstance(lam, (int, float)) or not math.isfinite(lam):
                problems.append(f"transformation {did}: {c} has no finite lambda ({lam!r})")
    return tr, problems


def check_transformation_copy(out_dir):
    """R12.21: after saving, the transformation section of PipelineSchemas.json equals planner.json's
    (records left out)."""
    saved = load_json(out_dir / SCHEMA_FILE)["transformation"]
    planned = _transformation_copy(load_json(out_dir / "planner.json")["transformation"])
    if json.dumps(saved, sort_keys=True) != json.dumps(planned, sort_keys=True):
        raise CombinerError(f"{out_dir}/{SCHEMA_FILE}: transformation differs from planner.json transformation (R12.21)")


# ---------------------------------------------------------------------- #
# C4 Missing value treatment -> schemas
# ---------------------------------------------------------------------- #
def missing_treatment(profile, planner, removed):
    mt = _need(planner, "missing_treatment", "planner.json")
    regressors = mt.get("continuous_columns", [])
    locations, checks = {}, {}
    for col in regressors:
        ids, by_source = missing_locations(profile, col)
        if not ids:
            continue
        gone = [i for i in ids if i in removed]
        fill = [i for i in ids if i not in removed]
        locations[col] = {"row_ids": ids, "n": len(ids), "by_source": by_source,
                          "removed_by_duplicates": len(gone), "cells_to_fill": len(fill)}
        step4 = mt.get("missing_row_ids", {}).get(col, [])
        checks[col] = "match" if fill == step4 else f"MISMATCH: step 4 has {len(step4)} rows, data validation {len(fill)}"
    not_treated = {}
    for col, t in profile["base"]["types"]["columns"].items():
        if col in regressors or t["role"] != "regressor":
            continue
        ids, _ = missing_locations(profile, col)
        if ids:
            not_treated[col] = f"{len(ids)} cells: {t['rule_type']} column, not continuous (R6.14)"
    return mt, locations, checks, not_treated


def missing_variants(mt, locations):
    """The missing value datasets (R12.11): M01.. from the Planner, or M00 = no treatment."""
    planned = [d for d in mt.get("datasets", []) if d.get("option") != "none"]
    if not locations or not planned:                     # nothing to treat -> one dataset
        return [("M00", "none", {"order": 4, "stage": "missing_treatment", "tool": None,
                                 "reason": "no missing value in the continuous regressors"})]
    return [(d["schema_id"], d["method"],
             {"order": 4, "stage": "missing_treatment", "tool": d["tool"], "path": d.get("path"),
              "function": d["tool"], "params": d["params"], "columns": d["columns"],
              "fill": {c: "missing_treatment.locations." + c for c in d["imputes"] if c in locations},
              "fit_on": "train", "apply_to": "test", "split": "shared_steps.split"}) for d in planned]


def encoding_variants(encoding):
    """The encoding options (R12.15): E01.. from the Planner, or E00 = no encoding."""
    if not encoding["columns"] or not encoding["options"]:
        return [("E00", "none", {"order": 5, "stage": "encoding", "tool": None,
                                 "reason": "no categorical regressor (categorical_columns: [])"})]
    cols = list(encoding["columns"])
    return [(o["encoding_id"], name,
             {"order": 5, "stage": "encoding", "option": f"encoding.options.{name}",
              "tool": o["tool"], "module": o["module"],
              "function": o["function"], "params": o["params"], "per_column": o["per_column"],
              "columns": cols, "keep": encoding["numeric_regressors_kept"],
              "expected_regressor_columns": o["expected_regressor_columns"],
              "fit_on": "train", "apply_to": "test", "split": "shared_steps.split"})
            for name, o in encoding["options"].items()]


def encoded_columns(encoding, option):
    """The columns step 5 writes for one encoding option (none for E00): step 6 never transforms them."""
    return list(encoding["options"].get(option, {}).get("encoded_columns", []))


def step_metrics(tr, method, cols):
    """R12.22: skewness and kurtosis of every continuous variable of one transformation dataset,
    copied from planner transformation.distribution_metrics: before and after for the transformed
    columns, before only (unchanged) for the others."""
    dm = tr.get("distribution_metrics") or {}
    after = (dm.get("after") or {}).get(method, {})
    out = {}
    for c, b in (dm.get("before") or {}).items():
        if c in cols and c in after:
            a = after[c]
            out[c] = {"transformed": True, "lambda_name": a.get("lambda_name"), "lambda": a["lambda"],
                      "skewness_before": a["skewness_before"], "skewness_after": a["skewness_after"],
                      "kurtosis_before": a["kurtosis_before"], "kurtosis_after": a["kurtosis_after"],
                      "distribution_validation_result": a["distribution_validation_result"]}
        else:
            out[c] = {"transformed": False, "skewness_before": b["skewness"], "skewness_after": b["skewness"],
                      "kurtosis_before": b["kurtosis"], "kurtosis_after": b["kurtosis"]}
    return out


def check_step_metrics(planner, t_vars):
    """R12.22: every step's skewness and kurtosis equal planner.json statistical_validation records."""
    recs = {(r["dataset_id"], r["variable_name"]): r
            for r in planner.get("transformation", {}).get("statistical_validation", {}).get("records", [])}
    problems = []
    for t_id, _, step in t_vars:
        for c, m in step.get("distribution_metrics", {}).items():
            r = recs.get((t_id, c))
            if r is None:
                problems.append(f"transformation {t_id}: no statistical validation record for {c}")
                continue
            want = {"skewness_before": r["skewness_before"], "kurtosis_before": r["kurtosis_before"],
                    "skewness_after": r["skewness_after"] if m["transformed"] else r["skewness_before"],
                    "kurtosis_after": r["kurtosis_after"] if m["transformed"] else r["kurtosis_before"]}
            if m["transformed"] != bool(r["transformation_applied"]) or any(m[k] != v for k, v in want.items()):
                problems.append(f"transformation {t_id}: {c} skewness/kurtosis differ from planner.json records (R12.22)")
    return problems


INPUT = "the output of step 5 (encoding): encoded categorical regressors, numeric regressors and the target"


def transformation_variants(tr, target):
    """The transformation datasets (R12.19): T01 none + the Planner's Box-Cox datasets (T10 y, T11 X)."""
    baseline = {"order": 6, "stage": "transformation", "input": INPUT, "tool": None,
                "reason": "baseline: X and y not transformed (R8.1, rule 7)"}
    if not tr.get("datasets"):
        return [("T01", "none", baseline)]
    out = []
    for did, d in tr["datasets"].items():
        if d.get("baseline"):
            out.append((did, "none", dict(baseline, dataset=f"transformation.datasets.{did}",
                                          distribution_metrics=step_metrics(tr, None, []))))
            continue
        opt = tr["options"][d["method"]]
        cols = d["regressors_transformed"] + ([target] if d["target_transformed"] else [])
        step = {"order": 6, "stage": "transformation", "dataset": f"transformation.datasets.{did}",
                "method": d["method"], "variant": d["variant"], "input": INPUT,
                "tool": opt.get("apply_tool"), "path": opt.get("apply_file"), "function": opt.get("apply_tool"),
                "lambdas": {lambda_key(tr, c): d["lambdas"][lambda_key(tr, c)] for c in cols},   # R8.20 names
                "params": {"params": {c: d["lambdas"][lambda_key(tr, c)] for c in cols}},       # the tool's keys
                "columns": cols,
                "regressors_transformed": d["regressors_transformed"], "target_transformed": d["target_transformed"],
                "lambda_source": f"transformation.lambdas.{d['method']} (observed train values; the same for "
                                 "every missing value dataset, R12.19)",
                "fit_on": "nothing (lambdas are fixed)", "apply_to": "train and test",
                "split": "shared_steps.split",
                "distribution_metrics": step_metrics(tr, d["method"], cols)}
        if d["target_transformed"]:
            step["inverse"] = {"tool": opt.get("inverse_tool"), "path": opt.get("inverse_file"),
                               "column": target, "lambda_name": lambda_key(tr, target),
                               "lambda": d["lambdas"][lambda_key(tr, target)],
                               "use": "predictions of the target back to the original scale"}
        out.append((did, d["method"], step))
    return out


def build_schemas(mt, locations, encoding, t_vars):
    """R12.16, R12.20 (your table): one chain, missing value dataset x encoding option x
    transformation dataset, steps in Executor order (4 missing, 5 encoding, 6 transformation)."""
    shared = [{"order": 1, "stage": "data_validation", "ref": "shared_steps.data_validation"},
              {"order": 2, "stage": "duplicates", "ref": "shared_steps.duplicates"},
              {"order": 3, "stage": "categorical_cleaning", "ref": "shared_steps.categorical_cleaning"}]
    schemas = []
    for m_id, method, m_step in missing_variants(mt, locations):
        for e_id, option, e_step in encoding_variants(encoding):
            untouched = encoded_columns(encoding, option)
            for t_id, t_method, t_step in t_vars:
                t = dict(t_step, untouched_encoded_columns=untouched)
                schemas.append({"schema_id": f"{m_id}-{e_id}-{t_id}", "parent": "base",
                                "missing_treatment": method, "encoding": option,
                                "transformation": t_id if t_method == "none" else f"{t_id} {t_method}",
                                "steps": shared + [m_step, e_step, t]})
    return schemas


# ---------------------------------------------------------------------- #
# Combine
# ---------------------------------------------------------------------- #
def combine(out_dir, verbose=True):
    """Read profile.json and planner.json in out_dir, write PipelineSchemas.json, return it."""
    out_dir = Path(out_dir)
    profile = load_json(out_dir / "profile.json")
    planner = load_json(out_dir / "planner.json")
    if profile is None or planner is None:
        raise CombinerError(f"{out_dir}: profile.json or planner.json is missing; run run_pipeline.py first")

    dv = data_validation_step(profile, planner)
    dup = duplicates_step(profile, planner)
    removed = set(dup["removed_row_ids"])
    cleaning = categorical_cleaning_step(profile, planner)
    mt, locations, checks, not_treated = missing_treatment(profile, planner, removed)
    encoding, enc_problems = encoding_step(profile, planner)
    target = profile["base"]["types"].get("target")
    tr, tr_problems = transformation_step(profile, planner, encoding, not_treated)
    m_vars, e_vars = missing_variants(mt, locations), encoding_variants(encoding)
    t_vars = transformation_variants(tr, target)
    schemas = build_schemas(mt, locations, encoding, t_vars)
    n_expected = len(m_vars) * len(e_vars) * len(t_vars)
    tr_problems += check_step_metrics(planner, t_vars)

    problems = [f"{c}: {v}" for c, v in checks.items() if v != "match"] + enc_problems + tr_problems
    planned = len([d for d in mt.get("datasets", []) if d.get("option") != "none"]) or 1
    if planned != len(m_vars):
        problems.append(f"planner lists {planned} missing value dataset(s), data validation gives {len(m_vars)}")
    if len(schemas) != n_expected:
        problems.append(f"{len(schemas)} schemas, expected {len(m_vars)} x {len(e_vars)} x {len(t_vars)}")
    t_regs = [c for c, v in tr.get("candidates", {}).items() if v == "regressor"]
    if set(t_regs) - set(encoding["numeric_regressors_kept"]) or set(t_regs) & set(encoding["columns"]):
        problems.append("transformation: a candidate regressor is encoded or not kept by step 5 (encoding)")
    if tr.get("datasets") and len(t_vars) != tr.get("possible_datasets", {}).get("total"):
        problems.append(f"planner lists {tr.get('possible_datasets', {}).get('total')} transformation dataset(s), "
                        f"the schemas use {len(t_vars)}")
    n_same = len(encoding["identical_options"]) - 1 if encoding["identical_options"] else 0
    distinct = len(m_vars) * (len(e_vars) - n_same) * len(t_vars)
    if len(e_vars) != encoding["total_possible_datasets"]:
        problems.append(f"planner lists {encoding['total_possible_datasets']} encoding dataset(s), the schemas use {len(e_vars)}")

    ds = profile["dataset"]
    result = {
        "dataset": {"name": ds.get("name"), "path": ds.get("path"), "target": ds.get("target"),
                    "target_type": profile["base"]["types"].get("target_type"), "n_rows": ds.get("n_rows")},
        "sources": {"facts": "profile.json", "choices": "planner.json"},
        "steps_included": STEPS_INCLUDED,
        "steps_not_included_yet": STEPS_LATER,
        "shared_steps": {"data_validation": dv, "duplicates": dup, "categorical_cleaning": cleaning,
                         "split": split_step(planner)},
        "missing_treatment": {
            "needs": ["data_validation"],
            "note": "The cells to fill come from data validation (step 1). The duplicates step is applied "
                    "first, so rows it removes are not filled (removed_by_duplicates).",
            "missing_values_found": bool(locations),
            "locations": locations,
            "methods": [m[1] for m in m_vars],
            "skipped": mt.get("skipped", {}),
            "not_treated": not_treated,
            "checks": checks,
        },
        "encoding": encoding,
        "transformation": tr,
        "combinations": {
            "missing_treatment": [m[0] + " " + m[1] for m in m_vars],
            "encoding": [e[0] + " " + e[1] for e in e_vars],
            "transformation": [t[0] + " " + (t[1] if t[1] == "none" else f"{t[1]}: {t[2]['variant']}")
                               for t in t_vars],
            "chain": "missing_treatment (step 4) -> encoding (step 5) -> transformation (step 6)",
            "formula": (f"{len(m_vars)} missing value dataset(s) x {len(e_vars)} encoding option(s) x "
                        f"{len(t_vars)} transformation dataset(s) = {len(schemas)}"),
            "schema_ids": f"{schemas[0]['schema_id']} .. {schemas[-1]['schema_id']}",
            "distinct_note": (f"{' and '.join(encoding['identical_options'])} give identical datasets"
                              if n_same else "every schema gives a different dataset"),
            "transformation_note": (f"{len(t_vars)} transformation datasets, not {len(t_vars)} lambda values: "
                                    "T01 none, then standard Box-Cox on y (T10) or X (T11), one lambda per "
                                    "variable, fitted on the observed train values and used for every "
                                    "missing value dataset (R12.19). On hold: "
                                    f"{', '.join(tr.get('on_hold', {})) or 'none'} (R8.21)."),
            "distinct_datasets": distinct,
        },
        "total_possible_datasets": len(schemas),
        "Ndtst": len(schemas),
        "schemas": schemas,
        "problems": problems,
    }
    save_json(out_dir / SCHEMA_FILE, result)
    check_encoding_copy(out_dir)
    check_transformation_copy(out_dir)
    if verbose:
        found = ", ".join(f"{c} {v['cells_to_fill']}" for c, v in locations.items()) or "none"
        print(f"  {ds.get('name')}: {SCHEMA_FILE} -> {result['combinations']['formula']} "
              f"({distinct} distinct); missing {[m[1] for m in m_vars]}, encoding {[e[1] for e in e_vars]} "
              f"on {list(encoding['columns']) or 'none'}; transformation {[t[0] for t in t_vars]}; "
              f"cells to fill: {found}"
              + (f"; PROBLEMS: {problems}" if problems else ""))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description="Combine profile.json and planner.json into PipelineSchemas.json")
    p.add_argument("out_dir", nargs="?", help="output/<name> folder of one dataset")
    p.add_argument("--all", metavar="FOLDER", help="every dataset folder inside FOLDER (e.g. output/)")
    a = p.parse_args(argv)
    if not a.out_dir and not a.all:
        p.error("give a dataset folder or --all")
    folders = sorted(d for d in Path(a.all).iterdir() if (d / "planner.json").exists()) if a.all else [Path(a.out_dir)]
    failed = 0
    for d in folders:
        try:
            combine(d)
        except CombinerError as e:
            failed += 1
            print(f"  {d.name}: FAILED: {e}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
