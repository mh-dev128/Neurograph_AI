import numpy as np
import pandas as pd

from neurograph.data.synthetic import generate_synthetic_ohlcv, synthetic_seed_for
from neurograph.experiments.runner import run_experiment
from neurograph.models.base import ForecastModel
from neurograph.models.registry import default_model_factories


def test_every_registered_model_follows_the_interface():
    X = pd.DataFrame(np.random.default_rng(0).standard_normal((120, 4)))
    y = pd.Series(np.random.default_rng(1).standard_normal(120) * 0.01)
    for name, factory in default_model_factories(seed=1).items():
        model = factory()
        assert isinstance(model, ForecastModel), name
        model.fit(X, y)
        pred = model.predict(X)
        assert pred.shape == (120,) and np.all(np.isfinite(pred)), name


def test_unfitted_model_raises():
    import pytest

    from neurograph.models.baselines import HistoricalMeanModel
    with pytest.raises(RuntimeError):
        HistoricalMeanModel().predict(pd.DataFrame({"a": [1.0]}))


def test_synthetic_data_is_reproducible_and_valid():
    a = generate_synthetic_ohlcv(n_days=400, seed=7)
    b = generate_synthetic_ohlcv(n_days=400, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert (a["High"] >= a[["Open", "Close"]].max(axis=1)).all()
    assert (a["Low"] <= a[["Open", "Close"]].min(axis=1)).all()
    assert synthetic_seed_for("AAPL") != synthetic_seed_for("MSFT")


def test_experiment_is_deterministic_for_fixed_seed():
    raw = generate_synthetic_ohlcv(n_days=500, seed=3)
    kwargs = dict(label="t", seed=42, initial_train=150, test_window=21, cost_bps=5,
                  n_lags=3, sma_windows=(5, 20), ema_spans=(12, 26), volatility_window=20,
                  trading_days=252)
    r1 = run_experiment(raw, **kwargs)
    r2 = run_experiment(raw, **kwargs)
    pd.testing.assert_frame_equal(r1.table, r2.table)
    assert set(r1.table.index) == {"zero_return", "historical_mean", "linear_regression",
                                   "ridge", "random_forest", "buy_and_hold"}
