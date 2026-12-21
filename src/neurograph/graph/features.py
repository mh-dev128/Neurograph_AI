"""Daily graph-level features from rolling correlation networks (numpy only, fast)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from neurograph.graph.builder import rolling_correlation


def graph_features(returns: pd.DataFrame, window: int = 60, threshold: float = 0.3) -> pd.DataFrame:
    """Return one row per date from the first full window onwards.

    avg_pair_corr        mean off-diagonal correlation (market co-movement)
    graph_density        share of asset pairs connected at ``threshold``
    largest_eigen_share  top eigenvalue / N, the strength of the common market mode
    mean_degree          average number of neighbours per asset
    """
    if returns.isna().any().any():
        raise ValueError("returns must not contain NaN")
    n_assets = returns.shape[1]
    if n_assets < 3:
        raise ValueError("graph features need at least three assets")
    pairs = n_assets * (n_assets - 1) / 2
    rows, idx = [], []
    for end in range(window - 1, len(returns)):
        C = rolling_correlation(returns, end, window)
        off = C[np.triu_indices(n_assets, k=1)]
        adj = (C >= threshold) & ~np.eye(n_assets, dtype=bool)
        eig_max = float(np.linalg.eigvalsh(C)[-1])
        rows.append({
            "avg_pair_corr": float(off.mean()),
            "graph_density": float(np.sum(off >= threshold) / pairs),
            "largest_eigen_share": eig_max / n_assets,
            "mean_degree": float(adj.sum(axis=1).mean()),
        })
        idx.append(returns.index[end])
    return pd.DataFrame(rows, index=pd.DatetimeIndex(idx, name=returns.index.name))
