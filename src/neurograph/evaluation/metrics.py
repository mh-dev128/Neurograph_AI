"""Forecast-error and trading metrics. Each is documented so it can be checked by hand."""

from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """1 - SS_res / SS_tot. Negative values mean worse than predicting the test mean."""
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot == 0.0:
        return float("nan")
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / ss_tot)


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Share of days with a non-zero forecast whose sign matches the sign of the outcome.

    A zero forecast makes no directional claim, so it is excluded. A model that always
    forecasts zero therefore gets NaN, not a misleading 0%.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    claim = y_pred != 0.0
    if not claim.any():
        return float("nan")
    return float(np.mean(np.sign(y_true[claim]) == np.sign(y_pred[claim])))


def annualised_sharpe(log_returns: pd.Series, trading_days: int = 252) -> float:
    """mean / std * sqrt(trading_days). Zero-volatility series return NaN."""
    std = float(log_returns.std(ddof=1))
    if not np.isfinite(std) or std == 0.0:
        return float("nan")
    return float(log_returns.mean() / std * np.sqrt(trading_days))


def max_drawdown(equity: pd.Series) -> float:
    """Most negative peak-to-trough fall of an equity curve (a value <= 0)."""
    drawdown = equity / equity.cummax() - 1.0
    return float(drawdown.min())


def block_bootstrap_sharpe_ci(
    log_returns: pd.Series,
    trading_days: int = 252,
    n_boot: int = 1000,
    block: int = 21,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Circular block-bootstrap confidence interval for the annualised Sharpe ratio.

    Resampling whole blocks keeps short-range dependence (volatility clustering) in
    the samples. If the interval contains 0, the Sharpe ratio is not distinguishable
    from zero with this sample.
    """
    x = np.asarray(log_returns, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2 * block:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)) % n
    samples = x[idx.reshape(n_boot, -1)[:, :n]]
    std = samples.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpe = samples.mean(axis=1) / std * np.sqrt(trading_days)
    sharpe = sharpe[np.isfinite(sharpe)]
    if sharpe.size == 0:
        return float("nan"), float("nan")
    return float(np.quantile(sharpe, alpha / 2)), float(np.quantile(sharpe, 1 - alpha / 2))
