import numpy as np
import pandas as pd
import pytest

from neurograph.data.synthetic import generate_synthetic_universe
from neurograph.data.validator import validate_ohlcv
from neurograph.experiments.ablation import run_feature_ablation
from neurograph.multimodal.fusion import fuse_features, late_fusion


def test_universe_is_valid_reproducible_and_correlated():
    u1 = generate_synthetic_universe(["A", "B", "C"], n_days=400, seed=5)
    u2 = generate_synthetic_universe(["A", "B", "C"], n_days=400, seed=5)
    for t in u1:
        pd.testing.assert_frame_equal(u1[t], u2[t])
        assert validate_ohlcv(u1[t], t).is_clean
    r = pd.DataFrame({t: np.log(df["Close"]).diff() for t, df in u1.items()}).dropna()
    assert (r.corr().to_numpy()[np.triu_indices(3, 1)] > 0.1).all()


def test_universe_rejects_duplicate_tickers():
    with pytest.raises(ValueError):
        generate_synthetic_universe(["A", "A", "B"], n_days=400)


def test_fusion_is_inner_join_and_rejects_nan():
    a = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=pd.RangeIndex(3))
    b = pd.DataFrame({"y": [5.0, 6.0]}, index=pd.RangeIndex(1, 3))
    out = fuse_features(a, b, prefixes=("p", "g"))
    assert list(out.columns) == ["p_x", "g_y"] and len(out) == 2
    with pytest.raises(ValueError):
        fuse_features(a, pd.DataFrame({"y": [1.0]}, index=pd.RangeIndex(1, 2)).reindex(range(3)))


def test_late_fusion_weights_are_validated():
    idx = pd.RangeIndex(4)
    f1, f2 = pd.Series(np.ones(4), index=idx), pd.Series(np.zeros(4), index=idx)
    assert np.allclose(late_fusion([f1, f2]), 0.5)
    assert np.allclose(late_fusion([f1, f2], [0.25, 0.75]), 0.25)
    with pytest.raises(ValueError):
        late_fusion([f1, f2], [0.5, 0.6])


def test_feature_ablation_runs_and_reports_each_set():
    universe = generate_synthetic_universe(["T", "A", "B", "C"], n_days=500, seed=9)
    table = run_feature_ablation(
        universe, "T", seed=1, initial_train=200, test_window=40, cost_bps=5, n_lags=3,
        graph_window=40, graph_threshold=0.3, trading_days=252,
        model_names=("ridge",),
    )
    assert set(table.index.get_level_values(0)) == {"price", "price+graph"}
    assert table["n_features"].loc[("price+graph", "ridge")] > table["n_features"].loc[("price", "ridge")]
