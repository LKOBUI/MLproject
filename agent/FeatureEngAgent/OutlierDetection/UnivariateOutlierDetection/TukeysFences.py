"""
Tukey's Fences (Outliear.txt, univariate method 4) — Q1, Q3, IQR.

Inner fences: Q1 - 1.5·IQR, Q3 + 1.5·IQR  -> outside = "mild" outlier
Outer fences: Q1 - 3·IQR,   Q3 + 3·IQR    -> outside = "extreme" outlier (Extreme IQR rule)
Score = distance beyond the box in IQR units (0 inside the box).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _univariate_common import report, select_continuous  # noqa: E402


def TukeysFences(df, columns=None, inner=1.5, outer=3.0, min_unique=10, fitted=None):
    """
    Returns dict: outliers {column: [rows]} (outside the inner fences), extreme {column: [rows]},
    scores (DataFrame), fences (DataFrame), fitted (pass to apply on test data), records.
    """
    X, _ = select_continuous(df, columns, min_unique, fitted)
    if fitted is None:
        q1, q3 = X.quantile(0.25), X.quantile(0.75)
        fitted = {"method": "TukeysFences", "columns": list(X.columns), "inner": inner,
                  "outer": outer, "q1": q1.to_dict(), "q3": q3.to_dict()}
    q1, q3 = pd.Series(fitted["q1"]), pd.Series(fitted["q3"])
    iqr = (q3 - q1).replace(0, np.nan)
    fences = pd.DataFrame({"Q1": q1, "Q3": q3, "IQR": q3 - q1,
                           "inner_low": q1 - fitted["inner"] * (q3 - q1),
                           "inner_high": q3 + fitted["inner"] * (q3 - q1),
                           "outer_low": q1 - fitted["outer"] * (q3 - q1),
                           "outer_high": q3 + fitted["outer"] * (q3 - q1)})
    scores = ((X - q3).clip(lower=0) + (q1 - X).clip(lower=0)) / iqr
    flags = scores > fitted["inner"]
    extreme = scores > fitted["outer"]
    print("\nTukey's fences:")
    print(fences.round(4).to_string())
    out, records = report("Tukey's Fences", f"outside Q1-{fitted['inner']}·IQR .. Q3+{fitted['inner']}·IQR",
                          X, flags, scores)
    records["level"] = [("extreme" if extreme.at[r, c] else "mild")
                        for r, c in zip(records["row"], records["column"])]
    ext = {c: extreme.index[extreme[c].fillna(False)].tolist() for c in extreme.columns}
    print("Extreme (outside outer fences): " + ", ".join(f"{c}: {len(v)}" for c, v in ext.items()))
    return {"outliers": out, "extreme": ext, "scores": scores, "fences": fences,
            "fitted": fitted, "records": records}
