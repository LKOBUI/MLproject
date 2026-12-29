"""
json_store: reads and writes profile.json and planner.json for one dataset.

    G2   profile.json holds facts (only the Profiler writes it).
         planner.json holds choices (only the Planner and Combiner write it).
    G10  Both live in output/<dataset_name>/.
    G13  facts_for(schema_id): base + the sections of the parent chain + the schema's own section.
    G14  clear_from_stage(stage): a run that starts at a stage rewrites that stage's sections and
         every later stage's sections, so no stale facts or choices are left behind.

Values are converted to plain JSON types when they are stored (numpy numbers, NaN -> null,
timestamps -> ISO text), so rules always compare plain Python values.
"""

import copy
import datetime
import json
import math
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

# The sections each stage owns. Step 6 options (planner missing_treatment) are planned right
# after stage 4, so a rerun from stage 4 rewrites them too. Steps 7 (encoding), 8
# (transformation) 9 (outliers on X) and
# 10 (multicollinearity) run at the end of stage 5. Later phases add
#   6 -> profile schemas[M].imputation; ...
STAGE_SECTIONS = {
    1: [("profile", "base.types"), ("planner", "data_validation")],
    2: [("profile", "base.duplicates"), ("planner", "duplicates")],
    3: [("profile", "base.categories"), ("planner", "categorical_cleaning")],
    4: [("profile", "base.missing"), ("planner", "missing_treatment")],
    5: [("planner", "split"), ("planner", "encoding"), ("planner", "transformation"),
        ("profile", "base.encoding"), ("profile", "base.outliers_X"), ("planner", "outlier_detection"),
        ("planner", "residual_analysis"),
        ("profile", "base.multicollinearity"), ("planner", "multicollinearity"),
        ("planner", "dimensionality_reduction")],
}


# Files and folders a stage writes next to the JSON files; removed with the stage's sections (G14).
STAGE_FILES = {5: ["split_info.pkl", "PipelineSchemas.json"]}   # PipelineSchemas.json: from every stage
STAGE_DIRS = {5: ["plots/step8", "plots/step10"]}


def to_jsonable(obj):
    """Plain JSON types: numpy numbers -> int/float, NaN/NaT/NA -> None, timestamps -> ISO text."""
    if obj is None or obj is pd.NaT or obj is pd.NA:
        return None
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, np.ndarray, pd.Index, pd.Series)):
        return [to_jsonable(v) for v in list(obj)]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if math.isnan(obj) or math.isinf(obj) else float(obj)
    if isinstance(obj, (datetime.datetime, datetime.date)):
        return obj.isoformat()
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return obj.as_posix()
    return str(obj)


def load_json(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


# A list of numbers that indent=2 spread over many lines (e.g. row_ids). Line breaks never occur
# inside a JSON string, so only real arrays match.
_NUMBER_LIST = re.compile(r"\[\n\s*(-?\d[\d.eE+-]*(?:,\n\s*-?\d[\d.eE+-]*)*)\n\s*\]")


def _compact_number_lists(text):
    return _NUMBER_LIST.sub(lambda m: "[" + ", ".join(v.strip() for v in m.group(1).split(",")) + "]", text)


def save_json(path, data):
    """Write through a temporary file, so a crash never leaves half a file. Lists of numbers
    (row_ids) are written on one line."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    text = json.dumps(to_jsonable(data), indent=2, ensure_ascii=False, allow_nan=False)
    tmp.write_text(_compact_number_lists(text))
    os.replace(tmp, path)


class JsonStore:
    def __init__(self, out_dir):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.profile_path = self.dir / "profile.json"
        self.planner_path = self.dir / "planner.json"
        self.profile = load_json(self.profile_path) or {"dataset": {}, "base": {}, "schemas": {}}
        self.planner = load_json(self.planner_path) or {}

    def _root(self, file):
        if file not in ("profile", "planner"):
            raise ValueError("file must be 'profile' or 'planner'")
        return self.profile if file == "profile" else self.planner

    def set(self, file, path, value):
        """Store value at a dotted section path, e.g. set("profile", "base.missing", {...})."""
        parts = path.split(".")
        node = self._root(file)
        for p in parts[:-1]:
            if not isinstance(node.get(p), dict):
                node[p] = {}
            node = node[p]
        node[parts[-1]] = to_jsonable(value)

    def get(self, file, path, default=None):
        node = self._root(file)
        for p in path.split("."):
            if not isinstance(node, dict) or p not in node:
                return default
            node = node[p]
        return node

    def _delete(self, file, path):
        parts = path.split(".")
        node = self._root(file)
        for p in parts[:-1]:
            node = node.get(p)
            if not isinstance(node, dict):
                return
        node.pop(parts[-1], None)

    def clear_from_stage(self, stage, files=True):
        """G14: remove the sections of this stage and of every later stage. files=False: only in memory,
        so a run that may still stop (R1.18) leaves output/<name>/ as it was."""
        for s, sections in STAGE_SECTIONS.items():
            if s >= stage:
                for file, path in sections:
                    self._delete(file, path)
        if not files:
            return
        for s, names in STAGE_FILES.items():
            if s >= stage:
                for name in names:
                    (self.dir / name).unlink(missing_ok=True)
        for s, names in STAGE_DIRS.items():
            if s >= stage:
                for name in names:
                    shutil.rmtree(self.dir / name, ignore_errors=True)

    def save(self):
        save_json(self.profile_path, self.profile)
        save_json(self.planner_path, self.planner)

    def facts_for(self, schema_id="base"):
        """G13: base facts + the sections along the parent chain + the schema's own sections."""
        merged = {"base": copy.deepcopy(self.profile.get("base", {}))}
        chain, sid = [], schema_id
        while sid and sid != "base":
            chain.append(sid)
            sid = self.profile["schemas"][sid]["parent"]
        for sid in reversed(chain):
            merged.update(copy.deepcopy({k: v for k, v in self.profile["schemas"][sid].items()
                                         if k != "parent"}))
        return merged

    def rel(self, path):
        """A file path relative to output/<dataset_name>/, as stored in profile.json (G6)."""
        return Path(path).resolve().relative_to(self.dir.resolve()).as_posix()
