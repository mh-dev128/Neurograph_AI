import numpy as np
import pandas as pd
import pytest

from neurograph.evaluation.comparison import evaluate_forecasts, run_walk_forward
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
from neurograph.models.baselines import HistoricalMeanModel, ZeroReturnModel


def test_error_metrics_hand_computed():
    y = np.array([1.0, 2.0, 3.0])
    p = np.array([1.0, 2.0, 5.0])
    assert mae(y, p) == pytest.approx(2 / 3)
    assert rmse(y, p) == pytest.approx(np.sqrt(4 / 3))
    assert r2(y, p) == pytest.approx(1 - 4 / 2)  # SS_tot = 2


def test_r2_constant_target_is_nan():
    assert np.isnan(r2(np.ones(4), np.zeros(4)))


def test_directional_accuracy():
    y = np.array([0.1, -0.2, 0.3, -0.1])
    p = np.array([0.5, -0.5, -0.1, -0.2])
    assert directional_accuracy(y, p) == pytest.approx(0.75)


def test_max_drawdown_and_sharpe():
    eq = pd.Series([1.0, 2.0, 1.0, 1.5])
    assert max_drawdown(eq) == pytest.approx(-0.5)
    flat = pd.Series([0.0] * 50)
    assert np.isnan(annualised_sharpe(flat))


def test_bootstrap_ci_brackets_mean_for_clear_signal():
    rng = np.random.default_rng(0)
    strong = pd.Series(0.002 + 0.01 * rng.standard_normal(1500))
    lo, hi = block_bootstrap_sharpe_ci(strong, n_boot=400, seed=1)
    assert lo > 0 and hi > lo


def test_splits_are_chronological_and_gapped():
    for tr, te in walk_forward_splits(200, initial_train=100, test_size=10, gap=1):
        assert tr.max() < te.min() - 1  # gap of at least one row
        assert np.array_equal(tr, np.arange(len(tr)))  # expanding window from the start


def test_splits_cover_each_test_row_once():
    seen = []
    for _, te in walk_forward_splits(150, 60, 15, gap=1):
        seen.extend(te.tolist())
    assert seen == list(range(60, 150))


def test_invalid_split_parameters_rejected():
    with pytest.raises(ValueError):
        list(walk_forward_splits(100, 0, 10))


def test_strategy_stays_in_cash_when_forecast_never_positive():
    idx = pd.RangeIndex(50)
    y = pd.Series(np.full(50, 0.01), index=idx)
    out = evaluate_forecasts(y, pd.Series(-np.ones(50), index=idx), cost_bps=5)
    assert out.metrics["total_return"] == pytest.approx(0.0)
    assert out.metrics["turnover_per_day"] == pytest.approx(0.0)


def test_transaction_cost_reduces_return():
    idx = pd.RangeIndex(40)
    y = pd.Series(np.zeros(40), index=idx)
    alternating = pd.Series(np.where(np.arange(40) % 2 == 0, 1.0, -1.0), index=idx)
    free = evaluate_forecasts(y, alternating, cost_bps=0)
    costly = evaluate_forecasts(y, alternating, cost_bps=50)
    assert costly.metrics["total_return"] < free.metrics["total_return"]


def test_walk_forward_models_never_see_test_rows(ohlcv):
    seen = {}

    class Spy(ZeroReturnModel):
        def fit(self, X, y):
            seen.setdefault("max_train_date", []).append(X.index.max())
            seen.setdefault("train_sizes", []).append(len(X))
            return self

    X = pd.DataFrame({"a": np.arange(200.0)}, index=pd.RangeIndex(200))
    y = pd.Series(np.zeros(200), index=X.index)
    run_walk_forward(X, y, {"spy": Spy}, initial_train=100, test_window=20, gap=1)
    # folds start at 100,120,...,180; with gap=1 training ends at start-2 in each fold
    test_starts = list(range(100, 200, 20))
    assert seen["max_train_date"] == [s - 2 for s in test_starts]


def test_walk_forward_runs_all_baselines(ohlcv):
    X = pd.DataFrame({"a": np.random.default_rng(3).standard_normal(300)}, index=pd.RangeIndex(300))
    y = pd.Series(np.random.default_rng(4).standard_normal(300) * 0.01, index=X.index)
    out = run_walk_forward(X, y, {"zero": ZeroReturnModel, "mean": HistoricalMeanModel},
                           initial_train=100, test_window=25, gap=1)
    assert set(out) == {"zero", "mean"}
    assert len(out["mean"].predictions) == 200
