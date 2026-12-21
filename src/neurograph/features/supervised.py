"""Build (X, y) for one-step-ahead return forecasting without temporal leakage.

Alignment contract:
    row t holds features computed from information available at the close of day t,
    and the target y_t is the log return from day t to day t+1.
    Therefore X_t never uses y_t or anything after t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

VOLATILITY_PREFIX = "volatility_"


def build_feature_matrix(df: pd.DataFrame, n_lags: int = 5) -> pd.DataFrame:
    """Causal feature matrix X. Rows need only past information; the last row is kept (used to forecast)."""
    required = {"Close", "Volume", "log_return"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input is missing columns: {sorted(missing)}. Run build_features() first.")
    if n_lags < 1:
        raise ValueError("n_lags must be >= 1")
    vol_cols = [c for c in df.columns if c.startswith(VOLATILITY_PREFIX)]
    ma_cols = [c for c in df.columns if c.startswith(("sma_", "ema_"))]
    if not vol_cols or not ma_cols:
        raise ValueError("Input must contain volatility and moving-average features")
    X = pd.DataFrame(index=df.index)
    for k in range(1, n_lags + 1):
        X[f"ret_lag_{k}"] = df["log_return"].shift(k)
    X["volatility"] = df[vol_cols[0]]
    for col in ma_cols:
        X[f"close_over_{col}"] = df["Close"] / df[col] - 1.0
    X["log_volume_change"] = np.log1p(df["Volume"]).diff()
    return X.loc[X.notna().all(axis=1)]


def make_supervised(df: pd.DataFrame, n_lags: int = 5) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) aligned on the same DatetimeIndex, with NaN rows removed."""
    X_all = build_feature_matrix(df, n_lags)
    y = df["log_return"].shift(-1).rename("target_next_log_return")
    valid = y.reindex(X_all.index).notna()
    return X_all.loc[valid], y.reindex(X_all.index).loc[valid]
