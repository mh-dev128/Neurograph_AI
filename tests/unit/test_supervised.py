import numpy as np
import pandas as pd
import pytest

from neurograph.features.supervised import make_supervised
from neurograph.features.technical import build_features


def _feats(df):
    return build_features(df, sma_windows=(5, 20), ema_spans=(12, 26), volatility_window=20)


def test_target_is_next_day_log_return(ohlcv):
    f = _feats(ohlcv)
    X, y = make_supervised(f, n_lags=3)
    t = X.index[10]
    nxt = f.index[f.index.get_loc(t) + 1]
    assert np.isclose(y.loc[t], f.loc[nxt, "log_return"])


def test_no_leakage_features_ignore_future(ohlcv):
    """Features at t must be unchanged when every price after the cutoff is altered."""
    cutoff = 90
    base_X, _ = make_supervised(_feats(ohlcv), n_lags=5)
    pert = ohlcv.copy()
    pert.iloc[cutoff + 1:, pert.columns.get_loc("Close")] *= 7.0
    pert.iloc[cutoff + 1:, pert.columns.get_loc("Volume")] *= 2.0
    pert.iloc[cutoff + 1:, pert.columns.get_loc("High")] *= 7.0
    pert.iloc[cutoff + 1:, pert.columns.get_loc("Low")] *= 7.0
    pert.iloc[cutoff + 1:, pert.columns.get_loc("Open")] *= 7.0
    new_X, _ = make_supervised(_feats(pert), n_lags=5)
    common = base_X.index[base_X.index <= ohlcv.index[cutoff]]
    pd.testing.assert_frame_equal(base_X.loc[common], new_X.loc[common])


def test_no_nans_and_aligned(ohlcv):
    X, y = make_supervised(_feats(ohlcv), n_lags=5)
    assert X.notna().all().all() and y.notna().all()
    assert X.index.equals(y.index)


def test_missing_inputs_raise(ohlcv):
    with pytest.raises(ValueError, match="Run build_features"):
        make_supervised(ohlcv, n_lags=3)
