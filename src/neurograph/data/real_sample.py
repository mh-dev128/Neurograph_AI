"""Loaders for the real-market sample files shipped in data/sample/ (see PROVENANCE.md)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from neurograph.data.schemas import INDEX_NAME, OHLCV_COLUMNS

SAMPLE_DIR = Path(__file__).resolve().parents[3] / "data" / "sample"
AAPL_FILE = SAMPLE_DIR / "aapl_ohlcv_2015_2017.csv"
MULTI_FILE = SAMPLE_DIR / "multi_asset_closes_2007_2016.csv"
REAL_OHLCV_TICKERS = ("AAPL",)
REAL_CLOSE_TICKERS = ("MSFT", "IBM", "SBUX", "AAPL", "GSPC")


def load_aapl_ohlcv(path: Path = AAPL_FILE) -> pd.DataFrame:
    """AAPL daily OHLCV, unadjusted, in the platform's OHLCV contract."""
    raw = pd.read_csv(path)
    df = pd.DataFrame({
        "Open": raw["AAPL.Open"], "High": raw["AAPL.High"], "Low": raw["AAPL.Low"],
        "Close": raw["AAPL.Close"], "Volume": raw["AAPL.Volume"].astype(float),
    })
    df.index = pd.DatetimeIndex(pd.to_datetime(raw["Date"]), name=INDEX_NAME)
    df = df.sort_index()[list(OHLCV_COLUMNS)]
    df.attrs = {"source": "real-sample", "ticker": "AAPL", "file": path.name}
    return df


def load_multi_asset_closes(path: Path = MULTI_FILE) -> pd.DataFrame:
    """Daily closes for MSFT, IBM, SBUX, AAPL and the S&P 500 index (2007 onwards)."""
    raw = pd.read_csv(path)
    raw["Date"] = pd.to_datetime(raw["Date"])
    closes = raw.set_index("Date").sort_index()[list(REAL_CLOSE_TICKERS)].astype(float)
    closes.index.name = INDEX_NAME
    closes.attrs = {"source": "real-sample", "file": path.name}
    return closes
