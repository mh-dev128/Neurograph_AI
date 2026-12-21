"""Reconcile logged forecasts with the realised next-day log returns from local data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from neurograph.features.technical import build_features
from neurograph.monitoring.prediction_log import PredictionLog


def realised_returns(ohlcv: pd.DataFrame) -> pd.Series:
    """Realised log return for each trading day d: log(Close_d / Close_{d-1}).

    A forecast issued at the close of day t targets day t+1 (next business day), so
    its outcome is the value at index t+1 of this series.
    """
    feats = build_features(ohlcv)
    return feats["log_return"].dropna()


def reconcile_ticker(log_path: Path, ticker: str, ohlcv: pd.DataFrame) -> dict[str, int]:
    """Attach every outcome that is now known. Returns counts for the report."""
    realised = realised_returns(ohlcv)
    with PredictionLog(log_path) as log:
        pending_before = len(log.frame(ticker).query("realised != realised"))
        updated = log.reconcile(ticker, realised)
        pending_after = len(log.frame(ticker).query("realised != realised"))
    return {"updated": updated, "pending_before": pending_before, "pending_after": pending_after}
