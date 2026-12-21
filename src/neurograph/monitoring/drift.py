"""Feature drift via the Population Stability Index (PSI).

Rule of thumb: PSI < 0.1 stable, 0.1 to 0.25 moderate shift, > 0.25 major shift.
Bin edges come from the reference sample only, so the reference defines what 'normal' means.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def psi(reference: pd.Series, current: pd.Series, bins: int = 10, eps: float = 1e-6) -> float:
    ref = reference.dropna().to_numpy(dtype=float)
    cur = current.dropna().to_numpy(dtype=float)
    if len(ref) < bins or len(cur) < bins:
        raise ValueError("each sample needs at least `bins` observations")
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    p = np.histogram(ref, bins=edges)[0] / len(ref) + eps
    q = np.histogram(cur, bins=edges)[0] / len(cur) + eps
    return float(np.sum((q - p) * np.log(q / p)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    cols = [c for c in reference.columns if c in current.columns]
    if not cols:
        raise ValueError("no shared columns to compare")
    rows = []
    for c in cols:
        value = psi(reference[c], current[c], bins=bins)
        status = "major shift" if value > 0.25 else ("moderate shift" if value > 0.1 else "stable")
        rows.append({"feature": c, "psi": value, "status": status})
    return pd.DataFrame(rows).set_index("feature").sort_values("psi", ascending=False)
