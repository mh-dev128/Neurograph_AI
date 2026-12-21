# Scale benchmark

Synthetic universes, 1500 days, graph window 60, one CPU core. Measured by `scripts/scale_benchmark.py`.

| Assets | Graph features (s) | PCA via SVD (s) |
|---|---|---|
| 5 | 0.17 | 0.000 |
| 20 | 0.21 | 0.001 |
| 50 | 0.37 | 0.006 |
| 100 | 0.90 | 0.010 |

Graph features are recomputed for every date, so the cost grows with dates times N squared.
Walk-forward models were not benchmarked at high asset counts. Their cost is not measured here.
