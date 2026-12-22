"""
Feature Engineering Pipeline Generator: the stage loop. This is the only script you run.

Phase 1 runs stages 1-5 on one base dataset:

    Stage 1  data types      Profile -> Plan -> Execute   raw -> B1
    Stage 2  duplicates      Profile -> Plan -> Execute   B1  -> B2
    Stage 3  category labels Profile -> Plan -> Execute   B2  -> B3
    Stage 4  missing values  Profile only                 B3
    Stage 5  train/test      Plan -> Execute              B3  -> B5 (+ train/test row_ids)

After each stage it checks that every fact the stage's rules need exists (G11) and saves the
JSON files, so a failed run still shows how far it got.

Usage (run from agent/PipelineGenerator/):
    python run_pipeline.py --config configs/auto_mpg.yaml            # one dataset
    python run_pipeline.py --all configs/                            # every config in the folder
    python run_pipeline.py --all configs/ --stop-after 3             # stages 1-3 only
    python run_pipeline.py --config configs/titanic.yaml --save-data # also write B1, B2, B3, B5 as CSV

Output per dataset, in output/<name>/ (G10):
    profile.json   facts      planner.json   choices      plots/step4/base/   missing-value plots
    data/          the datasets after each stage (only with --save-data)
"""

import argparse
import copy
import sys
import traceback
from pathlib import Path

import yaml

import executor
import planner
import profiler
from json_store import JsonStore
from rule_engine import HERE, Registry, check_fact_coverage, load_rules, load_thresholds

LAST_STAGE = 5          # phase 1

# Optional config keys and their defaults (the open items of Rule.ipynb).
CONFIG_DEFAULTS = {
    "read": {}, "ordinal_columns": {}, "sentinels": {}, "valid_ranges": {},
    "exclude_columns": [], "keep_columns": [], "duplicate_key_columns": [],
    "conflict_strategy": "most_complete", "valid_categories": {}, "category_mappings": {},
    "mnar_suspected": {}, "placeholder_tokens": None,
}
COLUMN_KEYS = ["ordinal_columns", "sentinels", "valid_ranges", "exclude_columns", "keep_columns",
               "duplicate_key_columns", "valid_categories", "category_mappings", "mnar_suspected"]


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
    bad = {key: [c for c in cfg[key] if c not in columns] for key in COLUMN_KEYS}
    bad = {k: v for k, v in bad.items() if v}
    if bad:
        raise ValueError(f"Config names columns that are not in the data: {bad}. Columns: {list(columns)}")


def run_one(config_path, stop_after, save_data, rules, thresholds, registry):
    cfg = load_config(config_path)
    ctx = Context(cfg, rules, thresholds, registry)
    ctx.store.clear_from_stage(1)            # G14: this run rewrites every stage from 1
    coverage = []

    def finish(stage, data, name):
        problems = check_fact_coverage(ctx.rules, ctx.view(), stage, ctx.target)   # G11
        for p in problems:
            print(f"  WARNING fact missing: {p}")
        coverage.extend(problems)
        ctx.store.save()
        if save_data and data is not None:
            (ctx.out_dir / "data").mkdir(exist_ok=True)
            data.to_csv(ctx.out_dir / "data" / f"{name}.csv")
        rows = f"{len(data)} rows" if data is not None else "no data change"
        print(f"  stage {stage} done ({rows})")

    df = executor.load_raw(cfg)                                    # R1.1: row_id
    check_config_columns(cfg, df.columns)
    n_raw = len(df)

    profiler.profile_types(df, ctx)                                # stage 1
    planner.plan(1, ctx)
    df = executor.apply_stage1(df, ctx)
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

    if stop_after >= 4:                                            # stage 4: measure only
        profiler.profile_missing(df, ctx)
        finish(4, None, None)

    if stop_after >= 5:                                            # stage 5
        planner.plan(5, ctx, df)
        df = executor.apply_stage5(df, ctx)
        finish(5, df, "B5")

    return summarise(ctx, n_raw, len(df), stop_after, coverage)


def summarise(ctx, n_raw, n_now, stop_after, coverage):
    """One line of results per dataset, read back from the two JSON files."""
    g = ctx.store.get
    notes = sum(len(g("profile", f"base.{s}.notes", []) or [])
                for s in ("types", "duplicates", "categories", "missing"))
    split = g("planner", "split", {}) or {}
    return {
        "name": ctx.cfg["name"], "status": "ok", "stages": stop_after,
        "rows": f"{n_raw}->{n_now}",
        "target_type": g("profile", "base.types.target_type"),
        "time": g("profile", "base.types.has_time_order"),
        "excluded": len(g("planner", "data_validation.exclude", {}) or {}),
        "dups_removed": len(g("planner", "duplicates.removed_row_ids", []) or []),
        "label_fixes": len(g("planner", "categorical_cleaning.label_fixes", {}) or {}),
        "typo_fixes": len(g("planner", "categorical_cleaning.typo_fixes", {}) or {}),
        "missing_rows_%": g("profile", "base.missing.rows_with_missing_pct"),
        "is_mcar": g("profile", "base.missing.is_mcar"),
        "split": f"{split.get('method')} {split.get('n_train')}/{split.get('n_test')}" if split else None,
        "notes": notes,
        "fact_warnings": len(coverage),
    }


def print_table(results):
    keys = ["name", "status", "rows", "target_type", "time", "excluded", "dups_removed",
            "label_fixes", "typo_fixes", "missing_rows_%", "is_mcar", "split", "notes", "fact_warnings"]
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
    args = p.parse_args(argv)

    rules, thresholds = load_rules(), load_thresholds()
    registry = Registry(thresholds)
    paths = [Path(args.config)] if args.config else sorted(Path(args.all).glob("*.yaml"))
    if not paths:
        sys.exit(f"No .yaml configs found in {args.all}")

    results = []
    for path in paths:
        print(f"\n=== {path.stem} ===")
        try:
            results.append(run_one(path, args.stop_after, args.save_data, rules, thresholds, registry))
        except Exception as e:  # one broken dataset must not stop the others
            if len(paths) == 1:
                traceback.print_exc()
            else:
                print(f"  FAILED: {type(e).__name__}: {e}")
            results.append({"name": path.stem, "status": f"FAILED ({type(e).__name__})"})
    print_table(results)
    return 0 if all(r["status"] == "ok" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
