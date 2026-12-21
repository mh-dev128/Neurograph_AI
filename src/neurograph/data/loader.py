"""Resolve market data. Real mode never silently substitutes synthetic data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from neurograph.data.real_sample import REAL_OHLCV_TICKERS, load_aapl_ohlcv
from neurograph.data.storage import load_dataset
from neurograph.data.synthetic import generate_synthetic_ohlcv, synthetic_seed_for

SOURCE_REAL = "Real data (sample: AAPL OHLCV, Feb 2015 to Feb 2017)"
SOURCE_SYNTHETIC = "Synthetic control (no predictable mean)"


def load_market_data(
    ticker: str, source: str, raw_dir: Path, interval: str, base_seed: int
) -> tuple[pd.DataFrame, str]:
    """Return (raw OHLCV, label). Real mode raises instead of falling back to synthetic data."""
    if source == SOURCE_REAL:
        path = Path(raw_dir) / f"{ticker}_{interval}.parquet"
        if path.exists():
            return load_dataset(path), f"{ticker} (downloaded real data)"
        if ticker in REAL_OHLCV_TICKERS:
            return load_aapl_ohlcv(), f"{ticker} (real sample, 2015 to 2017)"
        raise ValueError(f"No real data available for {ticker}. Run scripts/download_data.py to fetch it, "
                         "or choose the synthetic control.")
    seed = synthetic_seed_for(ticker, base_seed)
    return generate_synthetic_ohlcv(seed=seed), f"{ticker} (synthetic control, seed {seed})"
