"""
Rule engine: reads the three files in rules/ and applies the rules.

    rules/thresholds.json  the numbers of Rule.ipynb section 0.2 ("$NAME" in rules and registry)
    rules/rules.json       every WHEN/THEN row of Rule.ipynb as data (the format is described in its "_about")
    rules/registry.json    every tool: where it lives, its parameters, the columns it accepts, its status

Who uses what
    profiler.py      apply_rules(kind="label")  -> derived facts in profile.json (role, rule_type, is_mcar, ...)
                     Registry.call               -> runs the diagnostic tools
    planner.py       apply_rules(kind="choice") -> choices in planner.json
    executor.py      Registry.call               -> runs the treatment tools
    run_pipeline.py  check_fact_coverage         -> every fact a WHEN needs exists (G11)

Global rules enforced here
    G2   label rules may write only profile.json; choice rules only planner.json
    G5   Registry.status: a TODO or NEEDS PACKAGE tool is never used
    G9   a null fact never meets a condition (except not_true / is_null)
    G11  check_fact_coverage
"""

import contextlib
import copy
import importlib
import importlib.util
import io
import json
import re
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT_DIR = HERE.parent
RULES_DIR = HERE / "rules"
FEATURE_ENG_DIR = AGENT_DIR / "FeatureEngAgent"

MISSING = object()          # the path does not exist (different from a stored null)
KINDS = {"label", "choice", "measure", "fixed", "later"}


class RuleError(Exception):
    """A rule or registry entry that cannot be applied as written."""


# ---------------------------------------------------------------------- #
# Loading the rules/ files
# ---------------------------------------------------------------------- #
def load_thresholds(path=RULES_DIR / "thresholds.json"):
    """{name: value} from thresholds.json."""
    data = json.loads(Path(path).read_text())
    return {name: entry["value"] for name, entry in data["thresholds"].items()}


def load_rules(path=RULES_DIR / "rules.json"):
    """The list of rule rows, checked for the fields each kind needs."""
    rules = json.loads(Path(path).read_text())["rules"]
    for i, r in enumerate(rules):
        where = f"rules.json row {i} ({r.get('id', '?')})"
        for key in ("id", "step", "kind", "text"):
            if key not in r:
                raise RuleError(f"{where}: missing '{key}'")
        if r["kind"] not in KINDS:
            raise RuleError(f"{where}: kind must be one of {sorted(KINDS)}")
        if r["kind"] in ("label", "choice"):
            if "when" not in r or "then" not in r:
                raise RuleError(f"{where}: a {r['kind']} rule needs 'when' and 'then'")
        if r["kind"] == "choice" and "section" not in r:
            raise RuleError(f"{where}: a choice rule needs the planner.json 'section' it writes")
    return rules


def resolve_value(value, thresholds, variables=None):
    """'$NAME' -> threshold value, '{col}' / '{target}' -> the name; lists and dicts resolved inside."""
    if isinstance(value, str):
        if value.startswith("$"):
            if value[1:] not in thresholds:
                raise RuleError(f"Unknown threshold {value} (add it to thresholds.json)")
            return thresholds[value[1:]]
        if variables and value in ("{col}", "{target}"):
            return variables[value[1:-1]]
        return value
    if isinstance(value, list):
        return [resolve_value(v, thresholds, variables) for v in value]
    if isinstance(value, dict):
        return {k: resolve_value(v, thresholds, variables) for k, v in value.items()}
    return value


# ---------------------------------------------------------------------- #
# Paths such as "profile:base.types.columns.{col}.n_unique"
# ---------------------------------------------------------------------- #
def _expand(path, rule):
    """'@name' -> '<for_each>.{col}.name' and '@' -> '<for_each>.{col}'."""
    if not path.startswith("@"):
        return path
    if "for_each" not in rule:
        raise RuleError(f"{rule['id']}: '{path}' needs for_each")
    rest = path[1:]
    return rule["for_each"] + ".{col}" + (f".{rest}" if rest else "")


def _parts(path, variables):
    file, sep, rest = path.partition(":")
    if not sep or file not in ("profile", "planner", "config"):
        raise RuleError(f"Bad path {path!r}: start it with profile:, planner: or config:")
    parts = []
    for p in rest.split(".") if rest else []:
        if p in ("{col}", "{target}"):       # substituted after splitting, so names may contain dots
            p = str(variables[p[1:-1]])
        parts.append(p)
    return file, parts


def resolve(view, path, variables=None):
    """Value at path; MISSING if a key does not exist; None if the path runs into a stored null."""
    file, parts = _parts(path, variables or {})
    node = view[file]
    for p in parts:
        if node is None:
            return None
        if isinstance(node, dict) and p in node:
            node = node[p]
        elif isinstance(node, list) and p.isdigit() and int(p) < len(node):
            node = node[int(p)]
        else:
            return MISSING
    return node


def _write(view, path, value, mode, variables, writable, rule):
    file, parts = _parts(path, variables)
    if file not in writable:
        raise RuleError(f"{rule['id']}: a {rule['kind']} rule may not write {file} (G2)")
    node = view[file]
    for p in parts[:-1]:
        if not isinstance(node.get(p), dict):
            node[p] = {}
        node = node[p]
    if mode == "set":
        node[parts[-1]] = value
    else:
        if not isinstance(node.get(parts[-1]), list):
            node[parts[-1]] = []
        if value not in node[parts[-1]]:
            node[parts[-1]].append(value)


# ---------------------------------------------------------------------- #
# Conditions
# ---------------------------------------------------------------------- #
OPS = {
    "==": lambda x, v: x is not None and x == v,
    "!=": lambda x, v: x is not None and x != v,
    ">": lambda x, v: x is not None and x > v,
    ">=": lambda x, v: x is not None and x >= v,
    "<": lambda x, v: x is not None and x < v,
    "<=": lambda x, v: x is not None and x <= v,
    "in": lambda x, v: x is not None and x in v,
    "not_in": lambda x, v: x is not None and x not in v,
    "is_true": lambda x, v: x is True,
    "is_false": lambda x, v: x is False,
    "not_true": lambda x, v: x is not True,          # false or null (e.g. R6.5)
    "is_null": lambda x, v: x is None,
    "not_null": lambda x, v: x is not None,
    "empty": lambda x, v: x is not None and len(x) == 0,
    "non_empty": lambda x, v: x is not None and len(x) > 0,
    "in_range": lambda x, v: x is not None and v[0] <= x < v[1],
}


def evaluate(cond, view, thresholds, variables, rule):
    if cond == "always":
        return True
    if not isinstance(cond, dict):
        raise RuleError(f"{rule['id']}: a condition must be 'always' or an object, got {cond!r}")
    if "all" in cond:
        return all(evaluate(c, view, thresholds, variables, rule) for c in cond["all"])
    if "any" in cond:
        return any(evaluate(c, view, thresholds, variables, rule) for c in cond["any"])
    if "not" in cond:
        return not evaluate(cond["not"], view, thresholds, variables, rule)
    if cond.get("op") not in OPS:
        raise RuleError(f"{rule['id']}: unknown op {cond.get('op')!r}")
    x = resolve(view, _expand(cond["fact"], rule), variables)
    x = None if x is MISSING else x
    v = resolve_value(cond.get("value"), thresholds, variables)
    try:
        return bool(OPS[cond["op"]](x, v))
    except TypeError as e:
        raise RuleError(f"{rule['id']}: cannot test {cond['fact']}={x!r} {cond['op']} {v!r} ({e})") from e


def facts_in(rule):
    """Fact paths named in a rule's WHEN, with {col} shown as *, for planner.json facts_used."""
    out = []

    def walk(c):
        if isinstance(c, dict):
            for key in ("all", "any"):
                for sub in c.get(key, []):
                    walk(sub)
            if "not" in c:
                walk(c["not"])
            if "fact" in c:
                f = _expand(c["fact"], rule).replace("{col}", "*")
                f = f[len("profile:"):] if f.startswith("profile:") else f
                if f not in out:
                    out.append(f)

    walk(rule.get("when"))
    return out


# ---------------------------------------------------------------------- #
# Applying rules
# ---------------------------------------------------------------------- #
def _items(view, rule, target):
    if "for_each" not in rule:
        return [None]
    coll = resolve(view, rule["for_each"], {"target": target})
    return list(coll) if isinstance(coll, (dict, list)) else []


def apply_rules(rules, step, kind, view, thresholds, writable, target, phase=None):
    """
    Apply every rule of this step and kind, in file order. A row with a "phase" (e.g.
    "categorical_review") runs only when that phase is passed; rows without one run otherwise. view = {"profile": ..., "planner": ...,
    "config": ...}; the dicts are changed in place. Returns [{"id", "column"}] of the rows that fired.
    For choice rules, the rule ids and their facts are added to the section's "rules" and "facts_used".
    """
    fired = []
    for rule in rules:
        if rule["step"] != step or rule["kind"] != kind or rule.get("phase") != phase:
            continue
        hit = False
        for item in _items(view, rule, target):
            variables = {"col": item, "target": target}
            if not evaluate(rule["when"], view, thresholds, variables, rule):
                continue
            actions = rule["then"] if isinstance(rule["then"], list) else [rule["then"]]
            for action in actions:
                mode = "set" if "set" in action else "append"
                if mode not in action and "append" not in action:
                    raise RuleError(f"{rule['id']}: an action needs 'set' or 'append'")
                if "value_from" in action:
                    value = resolve(view, _expand(action["value_from"], rule), variables)
                    value = None if value is MISSING else copy.deepcopy(value)
                else:
                    value = copy.deepcopy(resolve_value(action.get("value"), thresholds, variables))
                _write(view, action[mode], value, mode, variables, writable, rule)
            hit = True
            fired.append({"id": rule["id"], "column": item})
        if hit and kind == "choice":
            section = view["planner"].setdefault(rule["section"], {})
            ids = section.setdefault("rules", [])
            if rule["id"] not in ids:
                ids.append(rule["id"])
            used = section.setdefault("facts_used", [])
            used.extend(f for f in facts_in(rule) if f not in used)
    return fired


def check_fact_coverage(rules, view, step, target):
    """
    G11: every profile.json fact named in a WHEN of this step must exist, as a value or as a
    stored null. Returns a list of problems (empty = fine). Planner and config paths are not
    checked, because a choice or a config answer may legitimately be absent.
    """
    problems = []
    for rule in rules:
        if rule["step"] != step or rule["kind"] not in ("label", "choice"):
            continue
        if "for_each" in rule and resolve(view, rule["for_each"], {"target": target}) is MISSING:
            problems.append(f"{rule['id']}: for_each {rule['for_each']} does not exist")
            continue
        items = _items(view, rule, target)

        def walk(c):
            if isinstance(c, dict):
                for key in ("all", "any"):
                    for sub in c.get(key, []):
                        walk(sub)
                if "not" in c:
                    walk(c["not"])
                if "fact" in c:
                    path = _expand(c["fact"], rule)
                    if not path.startswith("profile:"):
                        return
                    for item in items:
                        if resolve(view, path, {"col": item, "target": target}) is MISSING:
                            problems.append(f"{rule['id']}: {path.replace('{col}', str(item))} is missing")
                            break

        walk(rule["when"])
    return problems


# ---------------------------------------------------------------------- #
# Registry: find, check and call tools
# ---------------------------------------------------------------------- #
class Registry:
    def __init__(self, thresholds, path=RULES_DIR / "registry.json"):
        self.tools = json.loads(Path(path).read_text())["tools"]
        self.thresholds = thresholds
        self._modules = {}

    def entry(self, name):
        if name not in self.tools:
            raise RuleError(f"Tool {name!r} is not in registry.json")
        return self.tools[name]

    def status(self, name):
        """READY, TODO or NEEDS PACKAGE (a READY tool whose package is not installed). G5."""
        e = self.entry(name)
        pkg = e.get("requires_package")
        if e["status"] == "READY" and pkg and importlib.util.find_spec(pkg) is None:
            return "NEEDS PACKAGE"
        return e["status"]

    def params(self, name):
        """The registry parameters of a tool, with thresholds filled in."""
        return resolve_value(copy.deepcopy(self.entry(name).get("params", {})), self.thresholds)

    def module(self, name):
        e = self.entry(name)
        if "module" in e:
            return importlib.import_module(e["module"])
        rel = e["path"]
        if rel not in self._modules:
            file = FEATURE_ENG_DIR / rel
            if not file.exists():
                raise RuleError(f"{name}: {file} does not exist")
            # The tool's folder goes on sys.path, because tools import their neighbours
            # (e.g. "from common import ..." in CategoricalDataCleaning).
            folder = str(file.parent)
            if folder not in sys.path:
                sys.path.insert(0, folder)
            key = "fe_tool_" + re.sub(r"\W", "_", rel)
            spec = importlib.util.spec_from_file_location(key, file)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[key] = mod
            spec.loader.exec_module(mod)
            self._modules[rel] = mod
        return self._modules[rel]

    def function(self, name):
        return getattr(self.module(name), self.entry(name)["function"])

    def call(self, name, *args, quiet=True, **overrides):
        """
        Call a READY tool with its registry parameters plus overrides. quiet=True hides the
        tool's printed report and warnings (G6). Errors are raised; the caller decides.
        """
        status = self.status(name)
        if status != "READY":
            raise RuleError(f"{name} is {status} (G5)")
        kwargs = self.params(name)
        kwargs.update(overrides)
        fn = self.function(name)
        if not quiet:
            return fn(*args, **kwargs)
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fn(*args, **kwargs)
