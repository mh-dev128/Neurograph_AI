import numpy as np
import pandas as pd

from neurograph.features.technical import (
    add_returns,
    add_rolling_volatility,
    build_features,
)


def test_simple_and_log_returns_match_definition(ohlcv):
    out = add_returns(ohlcv)
    p = ohlcv["Close"]
    np.testing.assert_allclose(out["simple_return"].iloc[1:], (p / p.shift(1) - 1).iloc[1:])
    np.testing.assert_allclose(out["log_return"].iloc[1:], np.log(p / p.shift(1)).iloc[1:])


def test_sma_matches_manual_mean(ohlcv):
    out = build_features(ohlcv, sma_windows=(5,), ema_spans=(12,), volatility_window=20)
    assert np.isnan(out["sma_5"].iloc[3])
    assert np.isclose(out["sma_5"].iloc[10], ohlcv["Close"].iloc[6:11].mean())


def test_volatility_requires_returns(ohlcv):
    try:
        add_rolling_volatility(ohlcv, 20)
    except ValueError as exc:
        assert "add_returns" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_no_look_ahead_changing_future_does_not_change_past(ohlcv):
    """The core causality guarantee: features at t depend only on rows <= t."""
    cutoff = 80
    base = build_features(ohlcv)
    perturbed = ohlcv.copy()
    perturbed.iloc[cutoff + 1:, perturbed.columns.get_loc("Close")] *= 10.0
    perturbed.iloc[cutoff + 1:, perturbed.columns.get_loc("Volume")] *= 3.0
    changed = build_features(perturbed)
    past = base.index[: cutoff + 1]
    pd.testing.assert_frame_equal(base.loc[past], changed.loc[past])


def test_input_frame_is_not_mutated(ohlcv):
    before = ohlcv.copy()
    build_features(ohlcv)
    pd.testing.assert_frame_equal(ohlcv, before)


def test_feature_columns_present(ohlcv):
    out = build_features(ohlcv, sma_windows=(5, 20), ema_spans=(12, 26), volatility_window=20)
    for col in ["simple_return", "log_return", "sma_5", "sma_20", "ema_12", "ema_26", "volatility_20"]:
        assert col in out.columns


def test_intraday_timestamps_are_preserved():
    """Regression test: normalising the index would silently erase intraday times."""
    from neurograph.data.provider import normalize_ohlcv_frame
    idx = pd.to_datetime(["2024-01-02 09:30", "2024-01-02 10:30"])
    raw = pd.DataFrame({"Open": [1.0, 1.1], "High": [1.2, 1.3], "Low": [0.9, 1.0],
                        "Close": [1.1, 1.2], "Volume": [10.0, 12.0]}, index=idx)
    out = normalize_ohlcv_frame(raw)
    assert list(out.index) == list(idx)
