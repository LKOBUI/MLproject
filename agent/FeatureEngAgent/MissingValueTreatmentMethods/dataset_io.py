"""
Shared helpers: load a dataset (file path or DataFrame) and save a treated copy
as <dataset name>_<method>.<original extension>, keeping the original format.
"""

import os

import pandas as pd

_READERS = {
    ".csv": pd.read_csv,
    ".tsv": lambda p: pd.read_csv(p, sep="\t"),
    ".txt": lambda p: pd.read_csv(p, sep=None, engine="python"),
    ".xlsx": pd.read_excel,
    ".xls": pd.read_excel,
    ".parquet": pd.read_parquet,
    ".json": pd.read_json,
    ".feather": pd.read_feather,
    ".pkl": pd.read_pickle,
    ".pickle": pd.read_pickle,
}


def load_dataset(data, dataset_name=None, fmt="csv", out_dir=None):
    """
    Parameters
    ----------
    data : str (file path) or DataFrame
    dataset_name : name used for the output copies.
        File path -> defaults to the file name without extension.
        DataFrame -> defaults to "dataset".
    fmt : output format when data is a DataFrame (csv, xlsx, parquet, ...).
    out_dir : where copies are written. File path -> defaults to the file's folder;
        DataFrame -> current folder.

    Returns
    -------
    df, meta  where meta = {"name", "ext", "out_dir"}
    """
    if isinstance(data, (str, os.PathLike)):
        path = os.fspath(data)
        base, ext = os.path.splitext(os.path.basename(path))
        ext = ext.lower()
        if ext not in _READERS:
            raise ValueError(f"Unsupported file format '{ext}'. Supported: {list(_READERS)}")
        df = _READERS[ext](path)
        meta = {"name": dataset_name or base, "ext": ext,
                "out_dir": out_dir or os.path.dirname(os.path.abspath(path))}
    elif isinstance(data, pd.DataFrame):
        df = data.copy()
        meta = {"name": dataset_name or "dataset", "ext": "." + fmt.lower().lstrip("."),
                "out_dir": out_dir or os.getcwd()}
    else:
        raise TypeError("data must be a file path or a pandas DataFrame")
    return df, meta


def save_dataset(df, meta, method):
    """Write df as <name>_<method><ext> in meta['out_dir']; returns the path."""
    os.makedirs(meta["out_dir"], exist_ok=True)
    ext = meta["ext"]
    path = os.path.join(meta["out_dir"], f"{meta['name']}_{method}{ext}")
    if ext == ".csv":
        df.to_csv(path, index=False)
    elif ext == ".tsv":
        df.to_csv(path, sep="\t", index=False)
    elif ext == ".txt":
        df.to_csv(path, index=False)
    elif ext in (".xlsx", ".xls"):
        path = os.path.splitext(path)[0] + ".xlsx"   # pandas cannot write legacy .xls
        df.to_excel(path, index=False)
    elif ext == ".parquet":
        df.to_parquet(path, index=False)
    elif ext == ".json":
        df.to_json(path, orient="records", indent=2)
    elif ext == ".feather":
        df.reset_index(drop=True).to_feather(path)
    elif ext in (".pkl", ".pickle"):
        df.to_pickle(path)
    else:
        raise ValueError(f"Unsupported output format '{ext}'")
    print(f"Saved: {path}  (shape {df.shape})")
    return path
