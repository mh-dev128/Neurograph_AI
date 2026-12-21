# Gold, monthly (real data)

Command: `python scripts/run_gold_monthly.py`. Output: `results/gold_monthly.json`.
Data: monthly gold close from 1833, used from January 1990 (`data/sample/`, see PROVENANCE_GOLD.md).
Protocol: walk-forward, initial training 120 months, test window 12 months, 10 bps commission,
annualisation with 12 periods. Out-of-sample period: about 2000 to October 2026.

| Model | Directional accuracy | Total return | Sharpe | Sharpe 95% CI |
|---|---|---|---|---|
| Historical mean | 53.3% | +1047% | 0.79 | [0.29, 1.37] |
| Linear regression | 56.3% | +1004% | 0.85 | [0.35, 1.43] |
| Ridge | 56.0% | +994% | 0.84 | [0.34, 1.43] |
| Buy & hold (same period) | n/a | +1694% | 0.90 | [0.42, 1.45] |

## Reading the result
- The models have intervals that exclude zero, so their strategies earn positive risk-adjusted returns in this
  period. That is partly the long-run gold uptrend.
- They still **trail buy and hold** over the same period, on both total return and Sharpe. The forecasts add
  no value over a simple long position for gold in this test.
- Directional accuracy of 53% to 56% is a small edge, and the sample is about 26 years of monthly data
  (roughly 320 forecasts). Treat it as weak evidence at best.

## Limits
- Monthly frequency only. No daily gold series was reachable from this environment.
- Close prices only, so no OHLCV features.
