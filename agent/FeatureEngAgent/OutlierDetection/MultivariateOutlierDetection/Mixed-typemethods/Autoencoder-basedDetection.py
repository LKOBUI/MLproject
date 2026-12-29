"""
Autoencoder-based Detection (Outliear.txt, multivariate mixed-type method 4) — PyTorch with
encoded mixed features.

1. Encode: standardized continuous columns + one-hot encoded categorical columns.
2. Train a small autoencoder (input -> hidden -> bottleneck -> hidden -> input) to reproduce
   the rows, minimizing mean squared error.
3. Score = reconstruction error per row; rows unlike the rest reconstruct badly.
Rule: error > threshold ("chi2" = moment-matched chi-square cut-off at alpha 0.01, see _multivariate_common.py;
"robust" = median + 3·MAD_n; or a percentile).
Pass the returned `model` back with `model=` to score validation/test rows.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _multivariate_common import report, score_threshold, select_mixed  # noqa: E402


def _encode(data, num, cat, stats=None, dummy_columns=None):
    parts = []
    if num:
        if stats is None:
            stats = {"mean": data[num].mean(), "std": data[num].std(ddof=0).replace(0, 1)}
        parts.append((data[num] - stats["mean"]) / stats["std"])
    if cat:
        d = pd.get_dummies(data[cat].astype(str), dtype=float)
        if dummy_columns is not None:
            d = d.reindex(columns=dummy_columns, fill_value=0.0)
        dummy_columns = list(d.columns)
        parts.append(d)
    return pd.concat(parts, axis=1).values.astype(np.float32), stats, dummy_columns


def AutoencoderDetection(df, columns=None, hidden=None, bottleneck=None, epochs=200, lr=1e-3,
                         threshold="chi2", min_unique=10, random_state=42, model=None, alpha=0.01):
    """Returns dict: outliers [rows], error (Series), model, records."""
    import torch
    from torch import nn

    torch.manual_seed(random_state)
    if model is None:
        data, num, cat, dropped = select_mixed(df, columns, min_unique)
        Z, stats, dummies = _encode(data, num, cat)
        d = Z.shape[1]
        h, b = hidden or max(4, d // 2), bottleneck or max(2, d // 4)
        net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, b), nn.ReLU(),
                            nn.Linear(b, h), nn.ReLU(), nn.Linear(h, d))
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        T = torch.from_numpy(Z)
        for _ in range(epochs):
            opt.zero_grad()
            loss = ((net(T) - T) ** 2).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            err_train = ((net(T) - T) ** 2).mean(dim=1).numpy()
        model = {"method": "AutoencoderDetection", "numeric": num, "categorical": cat,
                 "stats": stats, "dummy_columns": dummies, "net": net,
                 "threshold": score_threshold(err_train, threshold, alpha), "rule": threshold,
                 "final_loss": float(loss)}
        print(f"Encoded features: {d} (numerical {len(num)}, one-hot {d - len(num)}); "
              f"layers {d}-{h}-{b}-{h}-{d}; final training loss {float(loss):.4f}")
    else:
        cols = model["numeric"] + model["categorical"]
        data = pd.DataFrame(df)[cols].dropna()
        dropped = len(df) - len(data)
        Z, _, _ = _encode(data, model["numeric"], model["categorical"], model["stats"],
                          model["dummy_columns"])
    with torch.no_grad():
        T = torch.from_numpy(Z)
        err = pd.Series(((model["net"](T) - T) ** 2).mean(dim=1).numpy(), index=data.index)
    mask = err > model["threshold"]
    idx, records = report("Autoencoder-based Detection",
                          f"reconstruction error > {model['threshold']:.4g} ({model['rule']})",
                          mask, err, dropped)
    return {"outliers": idx, "error": err, "model": model, "records": records}
