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
from pathlib import Path

import numpy as np
import pandas as pd

# The sections each stage owns. Phases 2 and 3 add stages 6-11:
#   6 -> profile schemas[M].imputation, planner missing_treatment;  7 -> encoding;  8 -> transformation; ...
STAGE_SECTIONS = {
    1: [("profile", "base.types"), ("planner", "data_validation")],
    2: [("profile", "base.duplicates"), ("planner", "duplicates")],
    3: [("profile", "base.categories"), ("planner", "categorical_cleaning")],
    4: [("profile", "base.missing")],
    5: [("planner", "split")],
}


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


def save_json(path, data):
    """Write through a temporary file, so a crash never leaves half a file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(to_jsonable(data), indent=2, ensure_ascii=False, allow_nan=False))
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

    def clear_from_stage(self, stage):
        """G14: remove the sections of this stage and of every later stage."""
        for s, sections in STAGE_SECTIONS.items():
            if s >= stage:
                for file, path in sections:
                    self._delete(file, path)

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
