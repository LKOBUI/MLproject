"""
CUSUM (Outliear.txt, time-series method 5) — custom implementation (tabular CUSUM, Page 1954).

Detects sustained shifts in the mean, not single spikes:
    S⁺_t = max(0, S⁺_{t-1} + (x_t - μ0) - k·σ)     S⁻_t = max(0, S⁻_{t-1} + (μ0 - x_t) - k·σ)
Alarm when S⁺_t > h·σ or S⁻_t > h·σ (defaults k = 0.5, h = 5); after an alarm the sums restart.
μ0 and σ come from the first `baseline` observations (default: the whole series), or pass
`target_mean` / `sigma` (for example from training data, note 8).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _timeseries_common import prepare_series, report  # noqa: E402


def CUSUM(data, column=None, time_column=None, k=0.5, h=5.0, baseline=None,
          target_mean=None, sigma=None, reset=True):
    """Returns dict: outliers [alarm rows], s_pos, s_neg, direction, mu0, sigma, records."""
    s = prepare_series(data, column, time_column)
    base = s.iloc[:baseline] if baseline else s
    mu0 = float(base.mean()) if target_mean is None else float(target_mean)
    sd = float(base.std(ddof=1)) if sigma is None else float(sigma)
    if not sd > 0:
        raise ValueError("sigma must be positive.")
    sp, sn = np.zeros(len(s)), np.zeros(len(s))
    direction = pd.Series("", index=s.index)
    hi = lo = 0.0
    for t, x in enumerate(s.values):
        hi = max(0.0, hi + (x - mu0) - k * sd)
        lo = max(0.0, lo + (mu0 - x) - k * sd)
        sp[t], sn[t] = hi, lo
        if hi > h * sd or lo > h * sd:
            direction.iloc[t] = "up" if hi > h * sd else "down"
            if reset:
                hi = lo = 0.0
    s_pos, s_neg = pd.Series(sp, index=s.index), pd.Series(sn, index=s.index)
    score = np.maximum(s_pos, s_neg) / sd
    print(f"Target mean μ0 = {mu0:.4g}, σ = {sd:.4g}, k = {k}, h = {h}")
    idx, records = report("CUSUM", f"S+ or S- > {h}·σ (k={k})", s, direction != "", score)
    records["direction"] = direction[direction != ""].values
    return {"outliers": idx, "s_pos": s_pos, "s_neg": s_neg, "direction": direction,
            "mu0": mu0, "sigma": sd, "records": records}
