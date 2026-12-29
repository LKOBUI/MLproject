"""
Executor: the only component that changes data.

Every change it makes is read from planner.json, so the next agent can repeat it from the
recipe alone. It never measures (Profiler) and never decides (Planner).

Phase 1 (stages 1-5) works on one dataset:
    load_raw      raw file -> DataFrame whose index is row_id (R1.1, G1)
    apply_stage1  planner.json data_validation      -> B1  (invalid cells, placeholders, conversions, text -> your
                                                          numbers, sentinels, ranges); numbers only from here
    apply_stage2  planner.json duplicates           -> B2  (KeepFirst, key conflicts)
    apply_stage3  planner.json categorical_cleaning -> B3  (your number -> number mappings)
    apply_stage5  planner.json split                -> B5  (rows with a missing target removed)
    Stage 4 changes nothing. The train/test row_ids stay in planner.json (R5.5).

Excluded columns (role = exclude) stay in the data; each step leaves them out of its analysis.

Phase 2 adds one dataset per schema (M01, M02, ...), fitted on train rows and applied to test
rows (G3), and saves fitted model objects under output/<name>/fitted/<schema_id>/ (G10, G15).
"""

import pandas as pd

from categories import StringDataError, text_columns
from rule_engine import AGENT_DIR

CONVERT_TO = {"numeric": "Numerical", "datetime": "DateTime"}


def load_raw(cfg):
    """Read the dataset as the config describes and add row_id as the index (R1.1, G1)."""
    path = AGENT_DIR / cfg["path"]
    if not path.exists():
        raise FileNotFoundError(f"{path} (the config path is relative to {AGENT_DIR})")
    read = dict(cfg.get("read") or {})
    # R1.21: keep "NA", "N/A", "NULL", "" ... as text, so step 1 sees and records them with their
    # row_ids instead of pandas turning them into NaN unseen. A config with na_values decides itself.
    if "na_values" not in read:
        read.setdefault("keep_default_na", False)
    if path.suffix.lower() in (".xls", ".xlsx"):
        df = pd.read_excel(path, **read)          # needs openpyxl (.xlsx) or xlrd (.xls)
    else:
        df = pd.read_csv(path, **read)
    df.columns = [str(c) for c in df.columns]
    if "row_id" in df.columns:
        raise ValueError("The data already has a column named 'row_id'; rename it in the config (read.names).")
    if cfg["target"] not in df.columns:
        raise ValueError(f"Target {cfg['target']!r} is not a column. Columns: {list(df.columns)}")
    df.index = pd.RangeIndex(len(df), name="row_id")
    return df


def apply_stage1(df, ctx):
    """R1.22 invalid cells -> NaN (by row_id), R1.2 placeholders -> NaN, R1.4/R1.5 conversions,
    R1.24 text labels -> your numbers, R1.26 no text left, R1.3 sentinels -> NaN, R1.7 out of range -> NaN."""
    dv = ctx.store.planner["data_validation"]
    out = df.copy()

    for col, values in dv.get("invalid_to_nan", {}).items():         # R1.22 (row_ids from R1.21)
        ids = {i for d in values.values() for i in d["row_ids"]}
        out[col] = out[col].mask(pd.Series(out.index.isin(ids), index=out.index))

    for col, tokens in dv["placeholders_to_nan"].items():            # R1.2
        s = out[col]
        out[col] = s.mask(s.notna() & s.astype(str).isin(tokens))

    if dv["convert"]:                                                 # R1.4, R1.5
        cols = list(dv["convert"])
        report = pd.DataFrame({"feature_type": [CONVERT_TO[dv["convert"][c]] for c in cols],
                               "subtype": "stored as text"}, index=cols)
        out = ctx.registry.call("convert_feature_types", out, report)

    for col, codes in dv["category_codes"].items():                  # R1.24
        # A label without a number would stay text, and check_numbers_only stops the run.
        out[col] = out[col].astype(object).map(lambda v: codes.get(str(v), v), na_action="ignore").infer_objects()
    check_numbers_only(out, ctx, "step 1")                           # R1.26

    for col, values in dv["sentinels_to_nan"].items():               # R1.3 (after conversion)
        out[col] = out[col].mask(out[col].isin(values))

    for col, row_ids in dv["range_to_nan"].items():                  # R1.7
        out[col] = out[col].mask(pd.Series(out.index.isin(row_ids), index=out.index))
    return out


def check_numbers_only(df, ctx, where):
    """R1.26: no column a step uses may hold text."""
    types = ctx.store.profile["base"]["types"]["columns"]
    bad = text_columns(df, [c for c in df.columns if types[c]["role"] != "exclude"])
    if bad:
        raise StringDataError(f"text left after {where} in {bad} (R1.26): the pipeline works on numbers only")


def apply_stage2(df, ctx):
    """R2.2 KeepFirst (drop the recorded extra copies), R2.4 resolve key conflicts."""
    dup = ctx.store.planner["duplicates"]
    # Same rows as KeepFirst, but row_id stays the index (KeepFirst resets it and saves a file).
    out = df.drop(index=dup["removed_row_ids"])
    kc = dup.get("key_conflicts")
    if kc:
        res = ctx.registry.call("ResolveConflictingRecords", out.reset_index(), kc["key_columns"],
                                strategy=kc["strategy"], dataset_name=ctx.cfg["name"],
                                out_dir=str(ctx.out_dir / "tool_files"))
        out = res["data"].set_index("row_id")
    return out


def apply_stage3(df, ctx):
    """R3.2 label fixes, R3.3 typo fixes, R3.4 your number -> number mapping, in that order. The first two
    are empty since R1.24: text labels are numbers from step 1 on."""
    cc = ctx.store.planner["categorical_cleaning"]
    out = df
    for key, case_insensitive in (("label_fixes", False), ("typo_fixes", False), ("consolidation", True)):
        if cc[key]:
            out, _ = ctx.registry.call("CategoryConsolidation", out, cc[key],
                                       case_insensitive=case_insensitive)
    check_numbers_only(out, ctx, "step 3")                            # R1.26
    return out


def apply_stage5(df, ctx):
    """R5.1: remove the rows with a missing target (G4). The split itself is row_ids in planner.json."""
    return df.drop(index=ctx.store.planner["split"]["removed_missing_target_row_ids"])
