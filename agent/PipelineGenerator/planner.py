"""
Planner: applies the "choice" rules of rules.json to the facts in profile.json and writes the
choices to planner.json. It never measures (Profiler) and never changes data (Executor).

Each planner.json section records what it chose plus the evidence:
    "rules":      the rule ids that fired, e.g. ["R1.2", "R1.4", "R1.9"]
    "facts_used": the facts those rules read, e.g. ["base.types.columns.*.numeric_parse_ratio"]

Phase 1 sections
    stage 1  data_validation       R1.2 R1.3 R1.4 R1.5 R1.7 R1.9
    stage 2  duplicates            R2.2 R2.3 R2.4
    stage 3  categorical_cleaning  R3.2 R3.3 R3.4
    stage 4  (none: step 4 only measures)
    stage 5  split                 R5.1-R5.5. The rules choose the method; plan_split then draws the
                                   row_ids. This is the one place the Planner reads data: it needs
                                   the row_ids, the target (stratify) and the time column (sort).

Phase 2 adds missing_treatment (step 6, with G5 'skipped' entries from the registry); the
Combiner then turns its options into schema IDs.
"""

import copy
import math

from rule_engine import RuleError, apply_rules, resolve_value

# Every section starts from these values; the rules fill in what applies.
SECTION_DEFAULTS = {
    1: {"data_validation": {"placeholders_to_nan": {}, "convert": {}, "sentinels_to_nan": {},
                            "range_to_nan": {}, "exclude": {}}},
    2: {"duplicates": {"method": "none", "removed_row_ids": [], "partial_flagged": [],
                       "key_conflicts": None}},
    3: {"categorical_cleaning": {"label_fixes": {}, "typo_fixes": {}, "consolidation": {}}},
    5: {"split": {"method": None, "test_size": "$TEST_SIZE", "random_state": "$RANDOM_STATE",
                  "stratify_by": None, "sort_by": None, "removed_missing_target_row_ids": []}},
}


def plan(stage, ctx, df=None):
    """Write this stage's planner.json sections. df is needed only for stage 5."""
    for section, defaults in SECTION_DEFAULTS.get(stage, {}).items():
        values = resolve_value(copy.deepcopy(defaults), ctx.thresholds)
        values.update({"rules": [], "facts_used": []})
        ctx.store.set("planner", section, values)
    fired = apply_rules(ctx.rules, stage, "choice", ctx.view(), ctx.thresholds,
                        writable={"planner"}, target=ctx.target)
    if stage == 5:
        plan_split(df, ctx)
    return fired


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
    sp["train_row_ids"] = sorted(int(i) for i in train)                # R5.5: row_ids only
    sp["test_row_ids"] = sorted(int(i) for i in test)
