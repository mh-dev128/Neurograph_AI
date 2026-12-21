# Changelog

## 0.5.0
- API uses the freshest local data (downloaded file first, then the real sample) and refuses stale data.
- Reconciliation: `scripts/reconcile.py`, `POST /reconcile/{ticker}`, and a step in `scripts/retrain.py`.
- Directional accuracy ignores zero forecasts (a zero-return model no longer shows 0%).
- Slippage term added to the cost model; cost sensitivity study on real AAPL.
- Real monthly gold test against buy and hold over the same out-of-sample period.
- Corrected the README test count.

## 0.4.0
- Real-mode data never falls back to synthetic data. Asset graph uses the real multi-asset closes in real mode.
- Feature ablation reports honestly when only one OHLCV asset is available.
- Prediction log (SQLite) with a no-same-day-issue rule, PSI drift monitoring, and a Monitoring tab.
- FastAPI service: results, live forecasts (refused on stale data), monitoring summary.
- Scheduled retraining script, scale benchmark, real-sample experiment script.
- Developer attribution in the sidebar, page header and footer. MIT licence.
- Fixed: ridge gradient missing a factor of 2; negation scope in the sentiment lexicon; intraday timestamps
  were being normalised away; forecast targets used the next calendar day instead of the next business day.

## 0.3.0
- LSTM and Transformer models, asset graph features, math lab, news pipeline, multimodal fusion, feature ablation.

## 0.2.0
- Classical models, walk-forward evaluation, bootstrap intervals, Streamlit dashboard.

## 0.1.0
- Data pipeline, validation, causal features, Parquet storage with checksums.
