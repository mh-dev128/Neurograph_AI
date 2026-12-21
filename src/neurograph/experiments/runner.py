"""Raw OHLCV in, reproducible model comparison out."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from neurograph.data.validator import clean_ohlcv
from neurograph.evaluation.comparison import ModelOutcome, run_walk_forward
from neurograph.features.supervised import make_supervised
from neurograph.features.technical import build_features
from neurograph.models.registry import available_factories
from neurograph.utils.reproducibility import set_global_seed


@dataclass
class ExperimentReport:
    label: str
    config: dict[str, Any]
    features: pd.DataFrame
    X: pd.DataFrame
    y: pd.Series
    outcomes: dict[str, ModelOutcome]
    benchmark_equity: pd.Series
    benchmark_metrics: dict[str, float]
    table: pd.DataFrame = field(default_factory=pd.DataFrame)


def _benchmark(y_oos: pd.Series, trading_days: int) -> tuple[pd.Series, dict[str, float]]:
    from neurograph.evaluation.metrics import (
        annualised_sharpe,
        block_bootstrap_sharpe_ci,
        max_drawdown,
    )

    equity = np.exp(y_oos.cumsum())
    lo, hi = block_bootstrap_sharpe_ci(y_oos, trading_days)
    metrics = {
        "total_return": float(equity.iloc[-1] - 1.0),
        "sharpe": annualised_sharpe(y_oos, trading_days),
        "max_drawdown": max_drawdown(equity),
        "sharpe_ci_low": lo,
        "sharpe_ci_high": hi,
    }
    return equity, metrics


def run_experiment(
    raw: pd.DataFrame,
    *,
    label: str,
    seed: int,
    initial_train: int,
    test_window: int,
    cost_bps: float,
    n_lags: int,
    sma_windows: tuple[int, ...],
    ema_spans: tuple[int, ...],
    volatility_window: int,
    trading_days: int,
    include_deep: bool = False,
) -> ExperimentReport:
    set_global_seed(seed)
    clean = clean_ohlcv(raw)
    features = build_features(
        clean, sma_windows=sma_windows, ema_spans=ema_spans,
        volatility_window=volatility_window, trading_days_per_year=trading_days,
    )
    X, y = make_supervised(features, n_lags=n_lags)
    outcomes = run_walk_forward(
        X, y, available_factories(seed, include_deep), initial_train, test_window,
        gap=1, cost_bps=cost_bps, trading_days=trading_days,
    )

    any_outcome = next(iter(outcomes.values()))
    y_oos = y.loc[any_outcome.predictions.index]
    bench_equity, bench_metrics = _benchmark(y_oos, trading_days)

    rows = []
    for name, o in outcomes.items():
        rows.append({"model": name, **o.metrics})
    rows.append({"model": "buy_and_hold", "mae": np.nan, "rmse": np.nan, "r2": np.nan,
                 "directional_accuracy": np.nan, "turnover_per_day": 0.0, **bench_metrics})
    table = pd.DataFrame(rows).set_index("model")

    config = {
        "label": label, "seed": seed, "initial_train": initial_train,
        "test_window": test_window, "cost_bps": cost_bps, "n_lags": n_lags,
        "sma_windows": list(sma_windows), "ema_spans": list(ema_spans),
        "volatility_window": volatility_window, "trading_days": trading_days,
        "rows_used": len(X), "out_of_sample_days": len(any_outcome.predictions),
        "target": "next-day log return", "include_deep": include_deep,
    }
    return ExperimentReport(
        label=label, config=config, features=features, X=X, y=y, outcomes=outcomes,
        benchmark_equity=bench_equity, benchmark_metrics=bench_metrics, table=table,
    )
