"""
Feature Engineering Pipeline Generator: the stage loop. This is the only script you run.

Phase 1 runs stages 1-5 on one base dataset:

    Stage 1  data types      Profile -> Plan -> Ask you -> Execute   raw -> B1
                             (R1.21: NaN and invalid cells first: empty, placeholder, special
                             characters, not a number; row_ids in profile and planner; -> NaN)
                             (R1.18: the categorical regressors you name in the config,
                             categorical_columns, required; the UVR only checks them:
                             UVR >= CATEGORICAL_UVR (0.2) -> warning and question)
                             (R1.24-R1.26: numbers only. category_mappings {text: number} is applied
                             to text columns; {number: text} only labels the numbers for you; text
                             without a number -> StringDataError)
    Stage 2  duplicates      Profile -> Plan -> Execute   B1  -> B2
    Stage 3  category labels Profile -> Plan -> Execute   B2  -> B3
    Stage 4  missing values  Profile -> Plan step 6       B3  (planner missing_treatment: one dataset per
                             implemented method: mean, median, mode; M00 when nothing is missing;
                             KNN (needs scaling), drop and the rest on hold. Nothing is fitted)
    Stage 5  train/test      Plan -> Execute              B3  -> B5 (+ train/test row_ids)
             then encoding   Profile the categories (train, test), then plan step 7 (onehot only, drop='first';
                             ordinal, label on hold: categories, codes, output columns); nothing is fitted
             then transform  Plan step 8 on the B5 train rows: standard Box-Cox (B); Box-Cox LLF on hold
                             lambdas, B/R/T configuration table, datasets T01, T10, T11 (T12 X+y on hold),
                             statistical validation and distribution plots (planner transformation)
             then outliers   Step 9 on the B5 train rows, regressors only: the multivariate methods the
                             Planner allows -> row_ids per method and variable (profile base.outliers_X)
             then residuals  Plan only (planner residual_analysis): methods, thresholds and empty result
                             fields for the Models agent; no model is fitted
             then correlation Step 10, Pearson only, on the B5 train rows: continuous regressors with
                             UVR >= PEARSON_MIN_UVR, 0.5 (planner multicollinearity: table of pairs)
             then combine    combiner.py: profile.json + planner.json -> PipelineSchemas.json
                             (data validation, duplicates, categorical cleaning, missing value
                             treatment, encoding, feature transformation) as one chain:
                             M x E x T (auto-mpg 3 x 1 x 3 = 9, M01-E01-T01 ..); Box-Cox goes on the
                             continuous columns after encoding, never on the encoded columns. No missing value -> M00,
                             no categorical -> E00, no eligible variable -> T01 only; the
                             planner's lambdas for every M, R12.19)

After each stage it checks that every fact the stage's rules need exists (G11) and saves the
JSON files, so a failed run still shows how far it got.

Usage (run from agent/PipelineGenerator/):
    python run_pipeline.py --config configs/auto_mpg.yaml            # one dataset
    python run_pipeline.py --all configs/                            # every config in the folder
    python run_pipeline.py --all configs/ --stop-after 3             # stages 1-3 only
    python run_pipeline.py --config configs/titanic.yaml --save-data # also write B1, B2, B3, B5 as CSV

R1.18: every config must name its categorical regressors (categorical_columns: [names], or [] for
none). Not set -> the run stops with CategoricalConfigError and says what to write. Your list always
has priority; the UVR never adds, removes or changes a variable. A variable you name with UVR >=
CATEGORICAL_UVR (thresholds.json, 0.2) is probably continuous: the run prints a WARNING naming it and,
in a terminal, asks whether to keep it. yes -> categorical; no -> the run stops so you can correct the
config (the last output stays). With --no-input or without a terminal it does not ask and keeps your
choice. categorical_high_uvr_confirmed: [names] in the config = confirmed for every run.

R1.24-R1.26: from step 1 on every used column holds numbers. A text column (regressor or target) needs a
number for every label in category_mappings, e.g. Sex: {female: 0, male: 1}; otherwise the run stops with
StringDataError, lists the labels, and the last output stays. For a numeric column, {1: usa, 2: europe}
is stored as labels for you (planner.json data_validation.category_labels); the data is not changed.

Output per dataset, in output/<name>/ (G10):
    profile.json   facts      planner.json   choices      plots/step4/base/   missing-value plots
    PipelineSchemas.json  schemas (Combiner)
    split_info.pkl train/test row_ids                     plots/step8/<method>/ distribution validation plots
                                                          plots/step10/base/ correlation heatmap and matrix
    data/          the datasets after each stage (only with --save-data)
"""

import argparse
import copy
import sys
import traceback
from pathlib import Path

import yaml

import categories
import combiner
import executor
import planner
import profiler
from json_store import JsonStore, load_json
from rule_engine import HERE, Registry, check_fact_coverage, load_rules, load_thresholds

LAST_STAGE = 5          # phase 1

# Optional config keys and their defaults (the open items of Rule.ipynb).
CONFIG_DEFAULTS = {
    "read": {}, "ordinal_columns": {}, "sentinels": {}, "valid_ranges": {},
    "exclude_columns": [], "keep_columns": [], "duplicate_key_columns": [],
    "conflict_strategy": "most_complete", "valid_categories": {}, "category_mappings": {},
    "mnar_suspected": {}, "placeholder_tokens": None,
    "categorical_columns": None,            # R1.18: required; null -> CategoricalConfigError
    "categorical_high_uvr_confirmed": [],   # R1.18: UVR >= CATEGORICAL_UVR on purpose -> no warning
}
COLUMN_KEYS = ["ordinal_columns", "sentinels", "valid_ranges", "exclude_columns", "keep_columns",
               "duplicate_key_columns", "valid_categories", "category_mappings", "mnar_suspected",
               "categorical_columns", "categorical_high_uvr_confirmed"]


class Context:
    """Everything a component needs for one dataset."""

    def __init__(self, cfg, rules, thresholds, registry):
        self.cfg = cfg
        self.target = cfg["target"]
        self.out_dir = HERE / "output" / cfg["name"]
        self.store = JsonStore(self.out_dir)
        self.rules = rules
        self.thresholds = thresholds
        self.registry = registry

    def view(self):
        """What rules can read: facts, choices and the config."""
        return {"profile": self.store.profile, "planner": self.store.planner, "config": self.cfg}


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    for key in ("name", "path", "target"):
        if not cfg.get(key):
            raise ValueError(f"{path}: '{key}' is required")
    for key, default in CONFIG_DEFAULTS.items():
        if cfg.get(key) is None:
            cfg[key] = copy.deepcopy(default)
    cfg["target"] = str(cfg["target"])
    return cfg


def check_config_columns(cfg, columns):
    """Every column the config names must exist, so a typo fails here and not deep in a step."""
    named = {key: cfg[key] if isinstance(cfg[key], (list, dict)) else [] for key in COLUMN_KEYS}
    bad = {key: [c for c in named[key] if c not in columns] for key in COLUMN_KEYS}
    bad = {k: v for k, v in bad.items() if v}
    if bad:
        raise ValueError(f"Config names columns that are not in the data: {bad}. Columns: {list(columns)}")


def run_one(config_path, stop_after, save_data, rules, thresholds, registry, ask=None):
    cfg = load_config(config_path)
    ctx = Context(cfg, rules, thresholds, registry)
    df = executor.load_raw(cfg)                                    # R1.1: row_id
    check_config_columns(cfg, df.columns)
    planner.check_categorical_config(cfg, df, thresholds)          # R1.18: stop before anything is cleared
    ctx.store.clear_from_stage(1, files=False)   # G14: this run rewrites every stage from 1
    coverage = []

    def finish(stage, data, name, also=()):
        problems = []
        for s in (stage, *also):
            problems += check_fact_coverage(ctx.rules, ctx.view(), s, ctx.target)   # G11
        for p in problems:
            print(f"  WARNING fact missing: {p}")
        coverage.extend(problems)
        ctx.store.save()
        if save_data and data is not None:
            (ctx.out_dir / "data").mkdir(exist_ok=True)
            data.to_csv(ctx.out_dir / "data" / f"{name}.csv")
        rows = f"{len(data)} rows" if data is not None else "no data change"
        print(f"  stage {stage} done ({rows})")

    n_raw = len(df)

    profiler.profile_types(df, ctx)                                # stage 1
    planner.plan(1, ctx)
    planner.plan_category_mappings(ctx)                            # R1.24-R1.26: numbers only; may stop
    planner.confirm_categorical(ctx, ask)                          # R1.18: your list (config); may stop
    profiler.apply_categorical_review(ctx)                         # R1.19, R1.20: rule_type
    df = executor.apply_stage1(df, ctx)
    ctx.store.clear_from_stage(2)                                  # G14: the old files, now it goes on
    finish(1, df, "B1")

    if stop_after >= 2:                                            # stage 2 (R2.5: before the split)
        profiler.profile_duplicates(df, ctx)
        planner.plan(2, ctx)
        df = executor.apply_stage2(df, ctx)
        finish(2, df, "B2")

    if stop_after >= 3:                                            # stage 3
        profiler.profile_categories(df, ctx)
        planner.plan(3, ctx)
        df = executor.apply_stage3(df, ctx)
        finish(3, df, "B3")

    if stop_after >= 4:                                            # stage 4: measure, then
        profiler.profile_missing(df, ctx)                          # plan step 6 options (they
        planner.plan(6, ctx)                                       # are only listed, nothing is
        finish(4, None, None, also=(6,))                           # fitted, so G3 holds)

    if stop_after >= 5:                                            # stage 5
        planner.plan(5, ctx, df)
        df = executor.apply_stage5(df, ctx)
        profiler.profile_encoding(df, ctx)                         # step 7: categories in train and test
        planner.plan(7, ctx)                                       # step 7: the encoding plan, nothing is fitted
        planner.plan(8, ctx, df)                                   # step 8 on train rows
        profiler.select_outlier_columns(df, ctx)                   # step 9: which regressors
        planner.plan(9, ctx)                                       # which methods; residual analysis plan
        profiler.profile_outliers(df, ctx)                         # row_ids they flag
        profiler.profile_multicollinearity(df, ctx)                # step 10: Pearson r and p-values
        planner.plan(10, ctx)                                      # table of pairs
        finish(5, df, "B5", also=(7, 8, 9, 10))
        combiner.combine(ctx.out_dir)                              # PipelineSchemas.json (step 12)

    return summarise(ctx, n_raw, len(df), stop_after, coverage)


def summarise(ctx, n_raw, n_now, stop_after, coverage):
    """One line of results per dataset, read back from the two JSON files."""
    g = ctx.store.get
    notes = sum(len(g("profile", f"base.{s}.notes", []) or [])
                for s in ("types", "duplicates", "categories", "missing", "outliers_X",
                          "multicollinearity"))
    split = g("planner", "split", {}) or {}
    return {
        "name": ctx.cfg["name"], "status": "ok", "stages": stop_after,
        "rows": f"{n_raw}->{n_now}",
        "target_type": g("profile", "base.types.target_type"),
        "time": g("profile", "base.types.has_time_order"),
        "excluded": len(g("planner", "data_validation.exclude", {}) or {}),
        "nan/invalid": "{}/{}".format(g("profile", "base.types.invalid_data.n_nan_cells", "-"),
                                      g("profile", "base.types.invalid_data.n_invalid_cells", "-")),
        "dups_removed": len(g("planner", "duplicates.removed_row_ids", []) or []),
        "label_fixes": len(g("planner", "categorical_cleaning.label_fixes", {}) or {}),
        "typo_fixes": len(g("planner", "categorical_cleaning.typo_fixes", {}) or {}),
        "missing_rows_%": g("profile", "base.missing.rows_with_missing_pct"),
        "is_mcar": g("profile", "base.missing.is_mcar"),
        "impute_datasets": "{} {}".format(g("planner", "missing_treatment.total_possible_datasets", "-"),
                                          ",".join(d["method"] for d in g("planner", "missing_treatment.datasets", []) or [])),
        "categorical": "{} {}{}".format(
            g("planner", "data_validation.categorical.status"),
            len(g("planner", "data_validation.categorical.selected", {}) or {}),
            " ({} warning)".format(len(g("planner", "data_validation.categorical.warnings", []) or []))
            if g("planner", "data_validation.categorical.warnings", []) else ""),
        "encoding": ",".join(g("planner", "encoding.options", {}) or {}) or "-",
        "transform": "{} {}".format(g("planner", "transformation.status"),
                                    (g("planner", "transformation.possible_datasets", {}) or {}).get("total", "-")),
        "outlier_rows": g("profile", "base.outliers_X.n_outlier_rows", "-"),
        "corr_pairs": len((g("planner", "multicollinearity", {}) or {}).get("Pearson Correlation", {}).get("table", [])),
        "split": f"{split.get('method')} {split.get('n_train')}/{split.get('n_test')}" if split else None,
        "schemas": _schema_count(ctx.out_dir),
        "notes": notes,
        "fact_warnings": len(coverage),
    }


def _schema_count(out_dir):
    doc = load_json(Path(out_dir) / combiner.SCHEMA_FILE)
    return doc["total_possible_datasets"] if doc else "-"


def print_table(results):
    keys = ["name", "status", "rows", "target_type", "time", "excluded", "nan/invalid", "dups_removed",
            "label_fixes", "typo_fixes", "missing_rows_%", "is_mcar", "impute_datasets", "categorical",
            "encoding", "transform", "outlier_rows", "corr_pairs", "split", "schemas", "notes", "fact_warnings"]
    rows = [[str(r.get(k, "")) for k in keys] for r in results]
    widths = [max(len(k), *(len(row[i]) for row in rows)) for i, k in enumerate(keys)]
    print("\n" + "  ".join(k.ljust(w) for k, w in zip(keys, widths)))
    for row in rows:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)))


def main(argv=None):
    p = argparse.ArgumentParser(description="Feature Engineering Pipeline Generator, phase 1 (stages 1-5)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", help="one dataset config (.yaml)")
    src.add_argument("--all", metavar="CONFIG_DIR", help="run every .yaml config in this folder")
    p.add_argument("--stop-after", type=int, default=LAST_STAGE, choices=range(1, LAST_STAGE + 1),
                   help=f"last stage to run (default {LAST_STAGE})")
    p.add_argument("--save-data", action="store_true", help="also save the dataset after each stage as CSV")
    p.add_argument("--no-input", action="store_true",
                   help="never ask (R1.18): keep the config's categorical variables and only warn")
    args = p.parse_args(argv)

    rules, thresholds = load_rules(), load_thresholds()
    registry = Registry(thresholds)
    paths = [Path(args.config)] if args.config else sorted(Path(args.all).glob("*.yaml"))
    if not paths:
        sys.exit(f"No .yaml configs found in {args.all}")

    ask = input if sys.stdin.isatty() and not args.no_input else None      # R1.18: only in a terminal
    results = []
    for path in paths:
        print(f"\n=== {path.stem} ===")
        try:
            results.append(run_one(path, args.stop_after, args.save_data, rules, thresholds, registry, ask))
        except Exception as e:  # one broken dataset must not stop the others
            if isinstance(e, (planner.CategoricalConfigError, categories.CategoryDataError)):   # a config fix
                print(f"  ERROR: {type(e).__name__}: {e}")
            elif len(paths) == 1:
                traceback.print_exc()
            else:
                print(f"  FAILED: {type(e).__name__}: {e}")
            results.append({"name": path.stem, "status": f"FAILED ({type(e).__name__})"})
    print_table(results)
    return 0 if all(r["status"] == "ok" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
