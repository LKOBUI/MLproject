"""
Gower Distance (Outliear.txt, multivariate mixed-type method 1) — numerical + categorical.

TODO: no Python API is attached to this method in Outliear.txt ("Gower similarity/distance").
Planned approach when an API is chosen (for example the `gower` package):
  1. Gower distance per pair of rows: numerical columns -> |x_i - x_j| / range,
     categorical columns -> 0 if equal else 1; average over the columns.
  2. Outlier score per row = mean distance to its k nearest rows (or pass the distance
     matrix to HDBSCAN.py as `distance_matrix`).
  3. Flag scores above the robust threshold (median + 3·MAD_n), as in the other methods.
"""


def GowerDistanceDetection(df, columns=None, k=5):
    # TODO: Gower distance outlier detection (no Python API given in Outliear.txt)
    raise NotImplementedError("TODO: GowerDistanceDetection (no Python API given in Outliear.txt)")
