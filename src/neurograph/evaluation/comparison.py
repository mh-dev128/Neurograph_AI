"""Run every model through identical walk-forward folds and score the results."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from neurograph.evaluation.metrics import (
    annualised_sharpe,
    block_bootstrap_sharpe_ci,
    directional_accuracy,
    mae,
    max_drawdown,
    r2,
    rmse,
)
from neurograph.evaluation.validation import walk_forward_splits
from neurograph.models.base import ForecastModel


@dataclass
class ModelOutcome:
    name: str
    predictions: pd.Series
    position: pd.Series
    strategy_log_returns: pd.Series
    strategy_equity: pd.Series
    metrics: dict[str, float] = field(default_factory=dict)


def _trading_metrics(log_returns: pd.Series, trading_days: int) -> dict[str, float]:
    equity = np.exp(log_returns.cumsum())
    return {
        "total_return": float(equity.iloc[-1] - 1.0),
        "sharpe": annualised_sharpe(log_returns, trading_days),
        "max_drawdown": max_drawdown(equity),
    }


def evaluate_forecasts(
    y_true: pd.Series,
    predictions: pd.Series,
    cost_bps: float,
    trading_days: int = 252,
    slippage_bps: float = 0.0,
) -> ModelOutcome:
    """Score forecasts on forecast-error metrics and on a long/flat strategy.

    Strategy: be fully invested on day t when the forecast made at t is positive,
    otherwise stay in cash. Each change of position pays ``cost_bps`` (commission) plus
    ``slippage_bps`` (price impact and spread). Both are flat assumptions: they do not
    model liquidity, order size or time-varying spreads.
    """
    y, p = y_true.to_numpy(), predictions.to_numpy()
    position = pd.Series((predictions > 0).astype(float), index=predictions.index)
    traded = position.diff().abs()
    traded.iloc[0] = position.iloc[0]
    costs = traded * ((cost_bps + slippage_bps) / 10_000.0)
    strat = position * y_true - costs
    equity = np.exp(strat.cumsum())

    metrics = {
        "mae": mae(y, p),
        "rmse": rmse(y, p),
        "r2": r2(y, p),
        "directional_accuracy": directional_accuracy(y, p),
        "total_return": float(equity.iloc[-1] - 1.0),
        "sharpe": annualised_sharpe(strat, trading_days),
        "max_drawdown": max_drawdown(equity),
        "turnover_per_day": float(traded.mean()),
    }
    lo, hi = block_bootstrap_sharpe_ci(strat, trading_days)
    metrics["sharpe_ci_low"] = lo
    metrics["sharpe_ci_high"] = hi
    return ModelOutcome(
        name="",
        predictions=predictions,
        position=position,
        strategy_log_returns=strat,
        strategy_equity=equity,
        metrics=metrics,
    )


def run_walk_forward(
    X: pd.DataFrame,
    y: pd.Series,
    factories: dict[str, Callable[[], ForecastModel]],
    initial_train: int,
    test_window: int,
    gap: int = 1,
    cost_bps: float = 5.0,
    trading_days: int = 252,
) -> dict[str, ModelOutcome]:
    """Fit a fresh model per fold on past data only and collect out-of-sample forecasts."""
    if not X.index.equals(y.index):
        raise ValueError("X and y must share the same index")
    folds = list(walk_forward_splits(len(X), initial_train, test_window, gap=gap))
    if not folds:
        raise ValueError("Not enough data for even one walk-forward fold")

    outcomes: dict[str, ModelOutcome] = {}
    for name, factory in factories.items():
        preds = np.full(len(X), np.nan)
        for train_idx, test_idx in folds:
            model = factory()
            if hasattr(model, "attach_history"):
                model.attach_history(X)  # causal: models may read earlier feature rows only
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            preds[test_idx] = model.predict(X.iloc[test_idx])
        oos = ~np.isnan(preds)
        outcome = evaluate_forecasts(
            y[oos], pd.Series(preds[oos], index=X.index[oos]), cost_bps, trading_days
        )
        outcome.name = name
        outcomes[name] = outcome
    return outcomes
