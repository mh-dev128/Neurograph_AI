"""Correlation networks. Edges are kept when the rolling correlation reaches a threshold.

Causality: the network at date t uses only returns in the window that ends on t.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd


def rolling_correlation(returns: pd.DataFrame, end: int, window: int) -> np.ndarray:
    """Correlation matrix of the window of rows (end - window, end] (inclusive of end)."""
    if window < 3:
        raise ValueError("window must be at least 3")
    if end < window - 1 or end >= len(returns):
        raise ValueError("window does not fit inside the data at this position")
    block = returns.iloc[end - window + 1: end + 1].to_numpy(dtype=float)
    if np.isnan(block).any():
        raise ValueError("returns window contains NaN")
    return np.corrcoef(block, rowvar=False)


def correlation_to_graph(corr: np.ndarray, names: list[str], threshold: float) -> nx.Graph:
    """Undirected weighted graph with an edge (i, j) when corr_ij >= threshold."""
    if not (-1.0 <= threshold <= 1.0):
        raise ValueError("threshold must be within [-1, 1]")
    G = nx.Graph()
    G.add_nodes_from(names)
    n = len(names)
    for i in range(n):
        for j in range(i + 1, n):
            w = float(corr[i, j])
            if w >= threshold:
                G.add_edge(names[i], names[j], weight=w)
    return G
