"""Market data providers.

Every provider returns a DataFrame that follows the OHLCV contract in
``schemas.py``: a timezone-naive ``DatetimeIndex`` named ``Date`` and the
columns Open, High, Low, Close, Volume.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import UTC, datetime

import pandas as pd

from neurograph.data.schemas import INDEX_NAME, OHLCV_COLUMNS


class DataProviderError(RuntimeError):
    """Raised when a provider cannot return usable data."""


class MarketDataProvider(ABC):
    """Interface that every market data source must implement."""

    name: str = "base"

    @abstractmethod
    def fetch_ohlcv(
        self, ticker: str, start: str, end: str | None, interval: str
    ) -> pd.DataFrame:
        """Return OHLCV data for ``ticker`` between ``start`` and ``end``."""


def normalize_ohlcv_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Convert a provider's raw frame into the OHLCV contract.

    Handles flat and two-level (ticker, field) column layouts, removes timezone
    information from the index and sorts chronologically. No values are invented.
    """
    if raw is None or raw.empty:
        raise DataProviderError("Provider returned no rows")

    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    missing = [c for c in OHLCV_COLUMNS if c not in df.columns]
    if missing:
        raise DataProviderError(f"Provider response is missing columns: {missing}")

    df = df.loc[:, list(OHLCV_COLUMNS)]
    index = pd.DatetimeIndex(pd.to_datetime(df.index))
    if index.tz is not None:
        index = index.tz_convert("UTC").tz_localize(None)
    df.index = index  # keep intraday time-of-day; never normalise timestamps
    df.index.name = INDEX_NAME
    return df.sort_index()


class YahooFinanceProvider(MarketDataProvider):
    """Daily/intraday OHLCV from Yahoo Finance through the ``yfinance`` package.

    Respect Yahoo's terms of use. This provider is for research; check licensing
    before any redistribution.
    """

    name = "yahoo"

    def fetch_ohlcv(
        self, ticker: str, start: str, end: str | None, interval: str
    ) -> pd.DataFrame:
        try:
            import yfinance as yf  # imported lazily so the rest of the package works without it
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise DataProviderError("Install the 'yfinance' package to use this provider") from exc

        raw = yf.download(
            ticker,
            start=start,
            end=end,
            interval=interval,
            auto_adjust=False,
            progress=False,
        )
        frame = normalize_ohlcv_frame(raw)
        frame.attrs["source"] = self.name
        frame.attrs["ticker"] = ticker
        frame.attrs["retrieved_at_utc"] = datetime.now(UTC).isoformat()
        return frame
