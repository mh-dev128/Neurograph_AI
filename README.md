# NeuroGraph AI

Developed by **Mohammad Hossein** · v0.5.0 · MIT License · research output only, not investment advice.

A financial AI research platform in Python. It answers one question carefully:

> Does a forecasting model contain information that survives transaction costs and statistical testing,
> compared with naive benchmarks, and does adding asset-relationship or news information change that?

The platform is built to report the answer honestly, including when the answer is "no".

![Dashboard: market view](docs/screenshots/dashboard-market.png)

## What is implemented

| Area | Implementation | Location |
|---|---|---|
| Configuration | Typed, validated YAML | `src/neurograph/config.py` |
| Data acquisition | Provider interface, Yahoo Finance adapter | `src/neurograph/data/provider.py` |
| Data quality | Detects and removes bad rows, never imputes | `src/neurograph/data/validator.py` |
| Causal features | Returns, SMA, EMA, rolling volatility | `src/neurograph/features/technical.py` |
| Supervised dataset | Next-day target with leak-free alignment | `src/neurograph/features/supervised.py` |
| Classical models | Naive baselines, linear, ridge, random forest | `src/neurograph/models/` |
| Deep models | LSTM and Transformer with chronological early stopping | `src/neurograph/models/deep.py` |
| Validation | Walk-forward with a one-day gap | `src/neurograph/evaluation/validation.py` |
| Metrics | MAE, RMSE, R², directional accuracy, Sharpe, drawdown, turnover | `src/neurograph/evaluation/metrics.py` |
| Statistics | Block-bootstrap confidence intervals for Sharpe | `src/neurograph/evaluation/metrics.py` |
| Asset graph | Rolling correlation networks, centrality, communities, graph features | `src/neurograph/graph/` |
| Math lab | PCA via SVD, power iteration, gradient descent, Newton, gradient checking | `src/neurograph/mathlab/` |
| News pipeline | Leakage-safe timing, de-duplication, lexicon sentiment | `src/neurograph/nlp/` |
| Multimodal | Feature fusion and late fusion with validation | `src/neurograph/multimodal/` |
| Feature ablation | Same folds and costs for every feature set | `src/neurograph/experiments/ablation.py` |
| Dashboard | Streamlit UI with nine tabs, real or synthetic mode | `dashboard/app.py` |
| API | FastAPI: results, live forecasts (stale data refused), monitoring | `src/neurograph/api/app.py` |
| Monitoring | SQLite prediction log with no same-day issue, PSI feature drift | `src/neurograph/monitoring/` |
| Retraining | Scheduled retrain script with dated history | `scripts/retrain.py` |
| Scale | Measured graph and PCA timings up to 100 assets | `research/scale_benchmark.md` |
| Automation | Tests and lint on Ubuntu and Windows | `.github/workflows/` |

## Real-market tests

| Test | Data | Result |
|---|---|---|
| AAPL daily | 2015 to 2017 (210 out-of-sample days) | No model shows a significant edge; buy and hold (+13.1%) beat every strategy |
| Gold monthly | 1990 to 2026 (monthly close) | Models have positive Sharpe intervals, but all trail buy and hold over the same period |
| Crypto, forex, 1-minute and 5-minute bars | not available here | Not tested |

Details: `research/real_market_results.md`, `research/gold_monthly_results.md`, `research/cost_sensitivity.md`.

## Real-market test (AAPL, 2015 to 2017)
Real daily data from `data/sample/`. No model shows a statistically distinguishable edge, and buy and hold
(+13.1%) beat every forecasting strategy. Full table and interpretation: `research/real_market_results.md`.

## Results (synthetic control, no predictable structure by design)

Full output: `results/AAPL_synthetic.json` and `results/ablation_AAPL_synthetic.json`.
Every Sharpe interval includes zero, so no model shows a statistically significant edge.

| Model | Directional accuracy | Sharpe | 95% CI |
|---|---|---|---|
| Ridge | 51.6% | 0.34 | [-0.44, 1.12] |
| Linear regression | 52.0% | 0.53 | [-0.24, 1.31] |
| Random forest | 48.2% | -0.44 | [-1.17, 0.35] |
| LSTM | 48.2% | -0.55 | [-1.41, 0.28] |
| Transformer | 48.5% | -0.55 | [-1.22, 0.21] |
| Buy & hold | n/a | -0.30 | [-1.05, 0.45] |

Feature ablation (same folds and costs; only features change). Graph features gave mixed results:
ridge's Sharpe moved from -0.54 to -0.40, while
random forest's moved from -0.24 to -0.44.
All of these intervals also include zero.

## Design principles
- **No look-ahead.** Features at day *t* use data up to *t*. Tests change future values and check that past
  features do not move. The same check covers graph features, deep-model predictions and news timing.
- **Causal splits.** Each fold trains on earlier data only, with a one-day gap.
- **No imputation.** Missing or invalid observations are removed and counted.
- **Uncertainty first.** Sharpe ratios come with confidence intervals; a large point estimate is not enough.
- **Reproducibility.** Seeds, configuration and checksums are recorded with every result.

## Quick start (Windows, PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install torch            # needed only for LSTM and Transformer

python -m pytest -q          # 92 tests (unit + real-data integration)
streamlit run dashboard/app.py
python scripts/run_experiment.py --ticker AAPL --synthetic --deep
python scripts/run_ablation.py --target AAPL --synthetic
```

Real data: run `python scripts/download_data.py` first, then choose "Real data" in the dashboard.

## Repository layout

```
config/            settings.yaml
src/neurograph/    the library (data, features, models, graph, nlp, mathlab, evaluation, experiments)
dashboard/         Streamlit application
scripts/           command-line entry points
tests/             unit tests (72)
research/          methodology, experiment log, limitations
results/           saved outputs of the commands above
docs/screenshots/  dashboard images
```

## Operations
Run the API, schedule retraining and monitoring: see `docs/operations.md`.
Known gaps: no hosted deployment, no automatic retraining without a scheduler, Docker image not built here,
and scale tests cover the graph and PCA stages only.

## Limitations
- The control data contains no real signal, so these results do not show whether an edge exists in real markets.
- Real-market evaluation has not been run from this environment. Validate across assets, regimes and years.
- News sentiment is a small transparent lexicon. The news ablation needs a licensed, timestamped news source.
- Deep models are small and trained on CPU without tuning.
- Costs are a flat assumption; shorting and borrowing costs are not modelled.
- See `research/limitations.md` for the full list.

## Data terms
Yahoo Finance data is for research use. Check the provider's terms before any redistribution.
Nothing in this project is investment advice.
