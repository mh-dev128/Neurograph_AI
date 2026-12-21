"""Synthetic market generators used as control data when live data is unavailable.

Returns follow a two-state volatility regime (volatility clustering) with NO predictable
mean component. A correct pipeline should not beat naive benchmarks on this data.
These series are NOT market data. They exist to test the pipeline and to guard against
false discoveries.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd

from neurograph.data.schemas import INDEX_NAME, OHLCV_COLUMNS


def _regime_sigma(n_days: int, rng: np.random.Generator, switch_probability: float) -> np.ndarray:
    state = np.zeros(n_days, dtype=int)
    for t in range(1, n_days):
        state[t] = 1 - state[t - 1] if rng.random() < switch_probability else state[t - 1]
    return np.where(state == 1, 0.025, 0.010), state


def _ohlcv_from_log_returns(
    log_ret: np.ndarray, sigma: np.ndarray, state: np.ndarray, rng: np.random.Generator,
    start: str, base_price: float, ticker: str, seed: int,
) -> pd.DataFrame:
    n = len(log_ret)
    close = base_price * np.exp(np.cumsum(log_ret))
    prev_close = np.r_[base_price, close[:-1]]
    open_ = prev_close * np.exp(0.3 * sigma * rng.standard_normal(n))
    high = np.maximum(open_, close) * (1 + 0.5 * sigma * np.abs(rng.standard_normal(n)))
    low = np.minimum(open_, close) * (1 - 0.5 * sigma * np.abs(rng.standard_normal(n)))
    volume = rng.lognormal(mean=13.0, sigma=0.3, size=n) * (1.0 + 2.0 * state)
    index = pd.bdate_range(start, periods=n, name=INDEX_NAME)
    df = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
                      index=index)[list(OHLCV_COLUMNS)]
    df.attrs = {"source": "synthetic", "seed": seed, "ticker": ticker,
                "retrieved_at_utc": datetime.now(UTC).isoformat()}
    return df


def generate_synthetic_ohlcv(
    n_days: int = 1500, seed: int = 42, start: str = "2019-01-02",
    annual_drift: float = 0.05, base_price: float = 100.0, switch_probability: float = 0.02,
) -> pd.DataFrame:
    if n_days < 300:
        raise ValueError("n_days must be at least 300")
    rng = np.random.default_rng(seed)
    sigma, state = _regime_sigma(n_days, rng, switch_probability)
    log_ret = annual_drift / 252 + sigma * rng.standard_normal(n_days)
    return _ohlcv_from_log_returns(log_ret, sigma, state, rng, start, base_price, "SYNTH", seed)


def generate_synthetic_universe(
    tickers: list[str], n_days: int = 1500, seed: int = 42, start: str = "2019-01-02",
    market_weight_range: tuple[float, float] = (0.4, 0.9),
) -> dict[str, pd.DataFrame]:
    """Several assets that share one market factor, so their correlations are real but
    the returns still have no exploitable mean. Each loading is fixed by the seed."""
    if len(set(tickers)) != len(tickers):
        raise ValueError("tickers must be unique")
    if n_days < 300:
        raise ValueError("n_days must be at least 300")
    rng = np.random.default_rng(seed)
    sigma, state = _regime_sigma(n_days, rng, 0.02)
    market = rng.standard_normal(n_days)
    out: dict[str, pd.DataFrame] = {}
    for k, ticker in enumerate(tickers):
        beta = rng.uniform(*market_weight_range)
        idio = rng.standard_normal(n_days)
        eps = beta * market + np.sqrt(1 - beta ** 2) * idio
        log_ret = 0.05 / 252 + sigma * eps
        leg_rng = np.random.default_rng(seed * 1000 + k)
        out[ticker] = _ohlcv_from_log_returns(log_ret, sigma, state, leg_rng, start,
                                              100.0 + 5 * k, ticker, seed)
    return out


def synthetic_seed_for(ticker: str, base_seed: int = 42) -> int:
    """Deterministic, ticker-specific seed so every symbol gets a distinct control series."""
    return base_seed + sum(ord(c) for c in ticker.upper())
