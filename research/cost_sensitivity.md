# Cost and slippage sensitivity (real AAPL sample)

Same forecasts for every row; only the cost assumption changes. Commission and slippage are flat
assumptions. Liquidity-dependent impact is NOT modelled.

| Model | Commission (bps) | Slippage (bps) | Total return | Sharpe | Turnover/day |
|---|---|---|---|---|---|
| ridge | 0 | 0 | +1.2% | 0.13 | 0.43 |
| ridge | 0 | 10 | -7.5% | -0.87 | 0.43 |
| ridge | 5 | 0 | -3.3% | -0.37 | 0.43 |
| ridge | 5 | 10 | -11.6% | -1.37 | 0.43 |
| ridge | 20 | 0 | -15.5% | -1.86 | 0.43 |
| ridge | 20 | 10 | -22.8% | -2.84 | 0.43 |
| ridge | 50 | 0 | -35.5% | -4.67 | 0.43 |
| ridge | 50 | 10 | -41.0% | -5.51 | 0.43 |
| random_forest | 0 | 0 | +12.7% | 1.18 | 0.46 |
| random_forest | 0 | 10 | +2.4% | 0.23 | 0.46 |
| random_forest | 5 | 0 | +7.4% | 0.70 | 0.46 |
| random_forest | 5 | 10 | -2.4% | -0.24 | 0.46 |
| random_forest | 20 | 0 | -7.0% | -0.72 | 0.46 |
| random_forest | 20 | 10 | -15.5% | -1.65 | 0.46 |
| random_forest | 50 | 0 | -30.3% | -3.45 | 0.46 |
| random_forest | 50 | 10 | -36.7% | -4.29 | 0.46 |
