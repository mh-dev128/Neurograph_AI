"""Integration tests on real market data shipped in data/sample/. No network is needed."""

import numpy as np
import pandas as pd

from neurograph.data.real_sample import load_aapl_ohlcv, load_multi_asset_closes
from neurograph.data.validator import clean_ohlcv
from neurograph.experiments.runner import run_experiment
from neurograph.graph.features import graph_features


def test_full_pipeline_on_real_aapl_is_finite_and_deterministic():
    raw = load_aapl_ohlcv()
    kwargs = dict(label="AAPL real sample", seed=42, initial_train=200, test_window=21, cost_bps=5,
                  n_lags=5, sma_windows=(5, 20), ema_spans=(12, 26), volatility_window=20,
                  trading_days=252, include_deep=False)
    r1 = run_experiment(raw, **kwargs)
    r2 = run_experiment(raw, **kwargs)
    pd.testing.assert_frame_equal(r1.table, r2.table)
    finite = r1.table.drop(columns=[c for c in r1.table.columns if c.startswith("sharpe_ci")]).drop(
        index="buy_and_hold")
    assert np.isfinite(finite["mae"].astype(float)).all()
    assert r1.config["out_of_sample_days"] > 150
    assert len(clean_ohlcv(raw)) == len(raw)  # real file needs no cleaning


def test_real_multi_asset_graph_features_are_valid():
    closes = load_multi_asset_closes()
    returns = np.log(closes).diff().dropna()
    gf = graph_features(returns, window=60, threshold=0.3)
    assert len(gf) > 1000
    assert gf["graph_density"].between(0, 1).all()
    assert gf["avg_pair_corr"].between(-1, 1).all()
    assert (gf["largest_eigen_share"] >= 1 / 5 - 1e-9).all()
