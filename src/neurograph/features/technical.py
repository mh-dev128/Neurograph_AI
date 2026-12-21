"""Backward-looking technical and statistical features.

Look-ahead rule: every value at index t is computed from rows <= t. Targets that
look forward (for example next-day return) belong to the modelling layer, not here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_returns(df: pd.DataFrame, price_col: str = "Close") -> pd.DataFrame:
    """Add simple and log returns: r_t = P_t / P_{t-1} - 1 and log(P_t / P_{t-1})."""
    out = df.copy()
    out["simple_return"] = out[price_col].pct_change()
    out["log_return"] = np.log(out[price_col]).diff()
    return out


def add_moving_averages(
    df: pd.DataFrame, windows: tuple[int, ...], price_col: str = "Close"
) -> pd.DataFrame:
    """Add simple moving averages. Values are NaN until a full window exists."""
    out = df.copy()
    for w in windows:
        out[f"sma_{w}"] = out[price_col].rolling(window=w, min_periods=w).mean()
    return out


def add_exponential_moving_averages(
    df: pd.DataFrame, spans: tuple[int, ...], price_col: str = "Close"
) -> pd.DataFrame:
    """Add exponential moving averages (adjust=False, recursive, causal)."""
    out = df.copy()
    for s in spans:
        out[f"ema_{s}"] = out[price_col].ewm(span=s, adjust=False, min_periods=s).mean()
    return out


def add_rolling_volatility(
    df: pd.DataFrame, window: int, trading_days: int = 252
) -> pd.DataFrame:
    """Add annualised rolling standard deviation of log returns."""
    if "log_return" not in df.columns:
        raise ValueError("Call add_returns() before add_rolling_volatility()")
    out = df.copy()
    rolling_std = out["log_return"].rolling(window=window, min_periods=window).std(ddof=1)
    out[f"volatility_{window}"] = rolling_std * np.sqrt(trading_days)
    return out


def build_features(
    df: pd.DataFrame,
    sma_windows: tuple[int, ...] = (5, 20),
    ema_spans: tuple[int, ...] = (12, 26),
    volatility_window: int = 20,
    trading_days_per_year: int = 252,
) -> pd.DataFrame:
    """Return a new DataFrame with all foundation features. The input is not modified."""
    out = add_returns(df)
    out = add_moving_averages(out, sma_windows)
    out = add_exponential_moving_averages(out, ema_spans)
    out = add_rolling_volatility(out, volatility_window, trading_days_per_year)
    return out
