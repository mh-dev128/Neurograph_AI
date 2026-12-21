"""Pick the freshest local OHLCV for a ticker: downloaded raw file first, then the real sample."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from neurograph.data.real_sample import REAL_OHLCV_TICKERS, load_aapl_ohlcv
from neurograph.data.storage import load_dataset


def resolve_ohlcv(ticker: str, raw_dir: Path, interval: str = "1d") -> tuple[pd.DataFrame, str]:
    """Return (OHLCV, label). Raises FileNotFoundError if no local data exists for the ticker."""
    ticker = ticker.upper()
    path = Path(raw_dir) / f"{ticker}_{interval}.parquet"
    if path.exists():
        return load_dataset(path), f"{ticker} downloaded ({path.name})"
    if ticker in REAL_OHLCV_TICKERS and interval == "1d":
        return load_aapl_ohlcv(), f"{ticker} real sample (2015 to 2017)"
    raise FileNotFoundError(f"No local data for {ticker}. Run scripts/download_data.py first.")
