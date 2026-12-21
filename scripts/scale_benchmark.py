"""Measure how the graph and linear-algebra stages scale with the number of assets.

    python scripts/scale_benchmark.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from neurograph.data.synthetic import generate_synthetic_universe  # noqa: E402
from neurograph.graph.features import graph_features  # noqa: E402
from neurograph.mathlab.linalg import pca  # noqa: E402

SIZES = (5, 20, 50, 100)
N_DAYS = 1500


def main() -> int:
    rows = []
    for n in SIZES:
        tickers = [f"T{i:03d}" for i in range(n)]
        universe = generate_synthetic_universe(tickers, n_days=N_DAYS, seed=7)
        returns = np.log(np.column_stack([df["Close"].to_numpy() for df in universe.values()]))
        import pandas as pd
        R = pd.DataFrame(np.diff(returns, axis=0), columns=tickers)
        t0 = time.perf_counter()
        graph_features(R, window=60, threshold=0.3)
        t_graph = time.perf_counter() - t0
        t0 = time.perf_counter()
        pca(R.to_numpy())
        t_pca = time.perf_counter() - t0
        rows.append((n, t_graph, t_pca))
        print(f"assets={n:4d}  graph_features={t_graph:8.2f}s  pca={t_pca:6.3f}s", flush=True)
    out = Path(__file__).resolve().parents[1] / "research" / "scale_benchmark.md"
    lines = ["# Scale benchmark", "",
             f"Synthetic universes, {N_DAYS} days, graph window 60, one CPU core. Measured by "
             "`scripts/scale_benchmark.py`.", "",
             "| Assets | Graph features (s) | PCA via SVD (s) |", "|---|---|---|"]
    lines += [f"| {n} | {g:.2f} | {p:.3f} |" for n, g, p in rows]
    lines += ["", "Graph features are recomputed for every date, so the cost grows with dates times N squared.",
              "Walk-forward models were not benchmarked at high asset counts. Their cost is not measured here."]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
