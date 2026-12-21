# Limitations

- **No real-market evidence yet in this repository.** Every reported result uses synthetic control data,
  which has no predictable structure by design. A pipeline that declines to find an edge here is correct,
  but it does not prove an edge exists in real markets.
- **Single asset and short horizon.** Results on one asset and one period are fragile. Validate across assets,
  regimes and years before drawing conclusions.
- **Costs are a flat assumption.** Slippage, market impact, shorting and borrowing costs are not modelled.
- **Long/flat strategy only.** Short selling and position sizing are not explored.
- **News sentiment is a transparent lexicon baseline.** It is small and not validated. The news pipeline
  enforces timing rules, but the ablation with real news requires a timestamped, licensed news source
  that this environment cannot access.
- **Deep models are small and trained on CPU.** They are not tuned. Negative results for them do not
  establish that deep learning cannot help with larger models, data or tuning.
- **Graph features depend on a correlation threshold and window.** Both are fixed here; conclusions can
  change with them.
- **Correlation is not causation** and the graph is not a causal model.
