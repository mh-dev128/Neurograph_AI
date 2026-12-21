# Real-market sample data: provenance

These files are real historical market data taken from public GitHub-hosted datasets.
They are included so that the pipeline can be tested on real prices without network access.

| File | Content | Source repository |
|---|---|---|
| `aapl_ohlcv_2015_2017.csv` | AAPL daily Open, High, Low, Close, Volume, Adjusted close | `plotly/datasets` (`finance-charts-apple.csv`) |
| `multi_asset_closes_2007_2016.csv` | Daily close for MSFT, IBM, SBUX, AAPL and the S&P 500 index (columns are quoted) | `stockdata` file in `plotly/datasets` |

The underlying prices originate from Yahoo Finance. Check Yahoo's terms and the repository's licence
before any redistribution. These files are for research testing only.

Limitations: the OHLCV sample covers one asset, about two years. The multi-asset file has close prices
only, so it can drive return and correlation analysis but not the OHLCV feature pipeline.
