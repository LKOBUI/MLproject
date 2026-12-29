"""
Category mappings (config category_mappings): the pipeline works on numbers only (R1.24-R1.26).

    text column     {female: 0, male: 1}        text -> number: applied in step 1. You must map every
                                                label; a label without a number -> StringDataError.
    numeric column  {1: usa, 2: europe}         number -> text: labels for you only. The data keeps the
                                                numbers; the labels are stored in planner.json.
    numeric column  {3: 2}                      number -> number: applied in step 3 (merges codes).

Both forms work: {old: new} and {new: [old, old, ...]}. Text is compared without case and outer spaces.
Several labels may get the same number (they become one category).

Used by profiler.py (n_unique after the mapping), planner.py (which mapping does what) and executor.py
(the check that no text is left).
"""

import math

import pandas as pd
import yaml

# Unquoted yes/no/on/off/true/false are booleans in YAML, so {no: 0, yes: 1} arrives as {False: 0, True: 1}.
YAML_BOOL = {True: ("yes", "true", "on"), False: ("no", "false", "off")}


class CategoryDataError(ValueError):
    """A problem you fix in the config or the data; printed without a traceback."""


class StringDataError(CategoryDataError):
    """R1.26: a column the pipeline uses contains text that has no number."""


class CategoryMappingError(CategoryDataError):
    """R1.24, R1.25: a category_mappings entry the pipeline cannot use."""


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def as_number(v):
    """The number a value or its text stands for ("3" -> 3), or None."""
    if isinstance(v, bool):
        return None
    try:
        x = float(str(v).strip())
    except ValueError:
        return None
    if not math.isfinite(x):
        return None
    return int(x) if x.is_integer() else x


def norm(v):
    return str(v).strip().casefold()


def value_map(col, mapping):
    """{old: new} from {old: new} or {new: [old, ...]}."""
    if not isinstance(mapping, dict):
        raise CategoryMappingError(f"category_mappings.{col} must be {{old: new}}, not {mapping!r}")
    out = {}
    for k, v in mapping.items():
        out.update({old: k for old in v} if isinstance(v, list) else {k: v})
    return out


def codes_for(labels, vmap):
    """({label: number}, [labels without a number]). A label that is a number itself keeps its value."""
    lookup = {norm(k): v for k, v in vmap.items() if not isinstance(k, bool)}
    for k, v in vmap.items():
        if isinstance(k, bool):
            for word in YAML_BOOL[k]:
                lookup.setdefault(word, v)
    codes, unmapped = {}, []
    for label in labels:
        number = lookup.get(norm(label), as_number(label))
        if is_number(number):
            codes[label] = number
        else:
            unmapped.append(label)
    return codes, unmapped


def unused_keys(labels, vmap):
    """Mapping keys that match no label of the data."""
    found = {norm(label) for label in labels}
    return [k for k in vmap if not found & (set(YAML_BOOL[k]) if isinstance(k, bool) else {norm(k)})]


def split_numeric_mapping(col, vmap):
    """For a numeric column: ("labels", {number: text}) or ("recode", {number: number})."""
    keys, values = [as_number(k) for k in vmap], list(vmap.values())
    if None not in keys and all(isinstance(v, str) for v in values):
        return "labels", dict(zip(keys, values))
    if None not in keys and all(is_number(v) for v in values):
        return "recode", dict(zip(keys, values))
    if all(isinstance(k, str) for k in vmap) and None in keys and all(is_number(v) for v in values):
        return "labels", {v: k for k, v in vmap.items()}       # {usa: 1}: the data already has the numbers
    raise CategoryMappingError(
        f"category_mappings.{col}: the column is numeric, so write {{number: label}} (labels for you, the data "
        f"keeps the numbers) or {{number: number}} (merges codes), not a mix: {vmap}")


def text_columns(df, columns):
    """Columns that still hold text (or any other non-number) after the conversions."""
    def numeric(s):
        return (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)
                or pd.api.types.is_datetime64_any_dtype(s) or not s.notna().any())
    return [c for c in columns if not numeric(df[c])]


def example_line(col, labels, codes):
    """A ready to paste config entry: the numbers you gave, then the next free ones."""
    used, entry, n = set(codes.values()), {}, 0
    for label in labels:
        if label in codes:
            entry[label] = codes[label]
            continue
        while n in used:
            n += 1
        entry[label] = n
        used.add(n)
    return yaml.safe_dump({str(col): entry}, default_flow_style=True, sort_keys=False, allow_unicode=True,
                          width=float("inf")).strip()[1:-1]


def string_data_error(where, found, max_labels=12):
    """The R1.26 error. found: {column: (all labels, {label: number}, [labels without a number])}."""
    lines, examples = [], []
    for col, (labels, codes, unmapped) in found.items():
        shown = ", ".join(repr(str(v)) for v in unmapped[:max_labels])
        more = f", ... ({len(unmapped)} in total)" if len(unmapped) > max_labels else ""
        lines.append(f"    {col}: {shown}{more}")
        if len(labels) <= max_labels:
            examples.append(f"      {example_line(col, labels, codes)}")
    text = (f"{where}: text found in {list(found)} (R1.26). The pipeline works on numbers only.\n"
            f"  Text without a number:\n" + "\n".join(lines) +
            f"\n  Fix: give every label a number in category_mappings, or put the column in exclude_columns.")
    if examples:
        text += ("\n  Example (choose the numbers yourself; for ordered categories follow the order):\n"
                 "    category_mappings:\n" + "\n".join(examples))
    return StringDataError(text)
