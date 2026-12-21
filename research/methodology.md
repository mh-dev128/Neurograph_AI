# Methodology

## Research question
Does a forecasting model contain information that survives transaction costs and statistical testing,
compared with naive benchmarks, and does adding asset-relationship (graph) or news information change that?

## Data
- Primary: daily OHLCV from Yahoo Finance via `scripts/download_data.py` (research use; check provider terms).
- Control: synthetic series with a two-state volatility regime and **no predictable mean**, plus a
  multi-asset variant with a shared market factor. These test the pipeline and guard against false discoveries.

## Causality
- Features at day *t* use only rows up to *t* (unit-tested by perturbing future prices).
- Target: log return from *t* to *t+1*.
- Walk-forward folds with an expanding window and a one-day gap between training targets and test features.
- Deep models read only the previous `seq_len` feature rows; their predictions are unit-tested for this.
- News is assigned to the first trading day whose close comes after publication; duplicates are removed.

## Models
Zero return, historical mean, linear regression, ridge, random forest, LSTM, Transformer.
All are refit per fold. Deep models use chronological early stopping on the last 15% of the training block.

## Evaluation
- Forecast error: MAE, RMSE, R², directional accuracy.
- Strategy: long when the forecast is positive, otherwise cash, with a cost per position change.
- Risk: total return, annualised Sharpe, maximum drawdown, turnover.
- Uncertainty: 95% circular block-bootstrap intervals (21-day blocks) for Sharpe.
- A strategy is only called significant when its interval lies entirely above zero.

## Ablation
Price features, price + graph features, and (when real news is supplied) price + graph + news.
Same folds, models and costs for every set, so differences are attributable to the features.
