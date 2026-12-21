"""Column contracts shared by every data provider and validator."""

from __future__ import annotations

from typing import Final

OHLCV_COLUMNS: Final[tuple[str, ...]] = ("Open", "High", "Low", "Close", "Volume")
PRICE_COLUMNS: Final[tuple[str, ...]] = ("Open", "High", "Low", "Close")
INDEX_NAME: Final[str] = "Date"
