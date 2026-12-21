import numpy as np
import pandas as pd

from neurograph.evaluation.comparison import evaluate_forecasts
from neurograph.evaluation.metrics import directional_accuracy
from neurograph.monitoring.prediction_log import PredictionLog
from datetime import date, datetime, timezone


def test_zero_forecast_has_no_directional_accuracy():
    y = np.array([0.1, -0.2, 0.3])
    assert np.isnan(directional_accuracy(y, np.zeros(3)))


def test_directional_accuracy_ignores_zero_forecasts():
    y = np.array([0.1, -0.2, 0.3, 0.4])
    p = np.array([0.5, 0.0, -0.1, 0.2])  # claims on days 0, 2, 3 -> hits on 0 and 3
    assert directional_accuracy(y, p) == 2 / 3


def test_slippage_reduces_return_like_commission():
    idx = pd.RangeIndex(40)
    y = pd.Series(np.zeros(40), index=idx)
    alt = pd.Series(np.where(np.arange(40) % 2 == 0, 1.0, -1.0), index=idx)
    a = evaluate_forecasts(y, alt, cost_bps=5, slippage_bps=0)
    b = evaluate_forecasts(y, alt, cost_bps=0, slippage_bps=5)
    assert np.isclose(a.metrics["total_return"], b.metrics["total_return"])


def test_log_summary_directional_matches_metric(tmp_path):
    with PredictionLog(tmp_path / "p.sqlite") as log:
        log.record("A", "zero_return", date(2024, 1, 5), 0.0,
                   issued_at=datetime(2024, 1, 4, tzinfo=timezone.utc), source="backtest")
        log.reconcile("A", pd.Series([0.01], index=pd.DatetimeIndex(["2024-01-05"])))
        assert np.isnan(log.summary("A", "zero_return")["directional_accuracy"])
