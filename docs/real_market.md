# Real-market data

## What is included
`data/sample/` contains two real datasets from public GitHub repositories (see `data/sample/PROVENANCE.md`):
- AAPL daily OHLCV, February 2015 to February 2017.
- Daily closes for MSFT, IBM, SBUX, AAPL and the S&P 500, March 2007 to March 2016.

## Downloading more data
`python scripts/download_data.py --tickers AAPL MSFT NVDA GOOGL AMZN SPY` uses Yahoo Finance through `yfinance`.
This needs internet access and is subject to Yahoo's terms. Choose "Real data" in the dashboard after downloading.

## Terms
Yahoo Finance data is for research. Check the terms before redistributing any result or dataset.
