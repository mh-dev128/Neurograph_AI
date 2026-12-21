"""Snapshot analysis of a correlation network: structure, centrality and communities."""

from __future__ import annotations

import networkx as nx
from networkx.algorithms import community


def summarise_graph(G: nx.Graph) -> dict[str, object]:
    n = G.number_of_nodes()
    if n == 0:
        raise ValueError("empty graph")
    degree = dict(G.degree())
    betweenness = nx.betweenness_centrality(G, weight=None)
    comps = list(nx.connected_components(G))
    parts = list(community.greedy_modularity_communities(G, weight="weight")) if G.number_of_edges() else []
    return {
        "nodes": n,
        "edges": G.number_of_edges(),
        "density": float(nx.density(G)),
        "connected_components": len(comps),
        "average_clustering": float(nx.average_clustering(G, weight="weight")) if G.number_of_edges() else 0.0,
        "most_central_asset": max(betweenness, key=betweenness.get),
        "degree": {k: int(v) for k, v in degree.items()},
        "betweenness": {k: float(v) for k, v in betweenness.items()},
        "communities": [sorted(c) for c in parts] if parts else [sorted(G.nodes())],
        "modularity": float(community.modularity(G, parts, weight="weight")) if parts else 0.0,
    }
