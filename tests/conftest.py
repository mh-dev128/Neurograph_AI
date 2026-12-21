from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    """Deterministic, valid 120-day OHLCV series."""
    rng = np.random.default_rng(0)
    n = 120
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * 1.005
    low = np.minimum(open_, close) * 0.995
    volume = rng.integers(1_000, 5_000, n).astype(float)
    idx = pd.bdate_range("2023-01-02", periods=n, name="Date")
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}, index=idx
    )


class FakeProvider:
    """Offline provider used by pipeline tests. Never touches the network."""

    name = "fake"

    def __init__(self, frames: dict[str, pd.DataFrame | Exception]):
        self.frames = frames

    def fetch_ohlcv(self, ticker, start, end, interval):
        value = self.frames[ticker]
        if isinstance(value, Exception):
            raise value
        return value.copy()


@pytest.fixture
def fake_provider_factory():
    return FakeProvider
