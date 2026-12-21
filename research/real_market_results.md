# Real-market results

Command: `python scripts/run_real_sample.py`. Output: `results/AAPL_real_sample.json`.
Data: AAPL daily OHLCV, 17 Feb 2015 to 16 Feb 2017 (`data/sample/`, see PROVENANCE.md).
Settings: initial training 252 days, test window 21 days, 5 bps per trade, seed 42, 210 out-of-sample days.

| Model | Directional accuracy | Total return | Sharpe | Sharpe 95% CI | MAE |
|---|---|---|---|---|---|
| Linear regression | 46.2% | -2.8% | -0.32 | [-2.31, 1.72] | 0.0093 |
| Ridge | 46.2% | -3.3% | -0.37 | [-2.32, 1.62] | 0.0093 |
| Random forest | 47.6% | +7.4% | 0.70 | [-1.56, 2.83] | 0.0093 |
| LSTM | 47.6% | +0.1% | 0.03 | [-1.63, 1.79] | 0.0090 |
| Transformer | 52.4% | +10.9% | 1.20 | [-1.03, 3.27] | 0.0089 |
| Buy & hold (benchmark) | n/a | +13.1% | 0.73 | [-1.82, 3.15] | n/a |

## Answer to "does it work on the real market?"
Not demonstrably, on this sample.

- No model has a positive out-of-sample R². The best MAE (about 0.0089) is only marginally better than
  the zero-return forecast (0.0088), which is in fact slightly better.
- Directional accuracy ranges from 46% to 52%. The Transformer's 52% is within chance for 210 days.
- Every Sharpe confidence interval contains zero. The strategies that made money (random forest,
  Transformer) do not have a statistically distinguishable edge.
- Buy and hold earned +13.1% over the period and no forecasting strategy beat it after costs.

Why the test cannot be stronger: 210 out-of-sample days from one stock and two years is far too little to
detect a small edge. The interval widths show this. Conclusions here are limited to this sample.

## Next steps to test properly
- Download at least 10 assets over 10+ years with `scripts/download_data.py` (needs Yahoo access).
- Report results across assets, and across subperiods, before drawing any conclusion.
