import numpy as np
import pandas as pd
import pytest

from neurograph.graph.analysis import summarise_graph
from neurograph.graph.builder import correlation_to_graph, rolling_correlation
from neurograph.graph.features import graph_features


def _returns(n=200, k=4, seed=0):
    rng = np.random.default_rng(seed)
    common = rng.standard_normal(n)
    data = np.column_stack([0.8 * common + 0.6 * rng.standard_normal(n) for _ in range(k)])
    return pd.DataFrame(data, columns=[f"A{i}" for i in range(k)],
                        index=pd.bdate_range("2020-01-01", periods=n, name="Date"))


def test_rolling_correlation_uses_only_the_window():
    R = _returns()
    end, w = 100, 30
    manual = np.corrcoef(R.iloc[end - w + 1: end + 1].to_numpy(), rowvar=False)
    np.testing.assert_allclose(rolling_correlation(R, end, w), manual)


def test_rolling_correlation_ignores_future_rows():
    R = _returns()
    base = rolling_correlation(R, 100, 30)
    changed = R.copy()
    changed.iloc[101:] *= 50
    np.testing.assert_allclose(base, rolling_correlation(changed, 100, 30))


def test_graph_features_are_causal_and_bounded():
    R = _returns()
    f = graph_features(R, window=40, threshold=0.3)
    assert f["graph_density"].between(0, 1).all()
    assert f["largest_eigen_share"].between(0.25, 1.0 + 1e-9).all()  # >= 1/N, <= 1
    changed = R.copy()
    changed.iloc[150:] *= 20
    g = graph_features(changed, window=40, threshold=0.3)
    pd.testing.assert_frame_equal(f.loc[: R.index[149]], g.loc[: R.index[149]])


def test_graph_builder_threshold_and_summary():
    names = ["A", "B", "C", "D"]
    corr = np.array([[1, .9, .1, .1], [.9, 1, .1, .1], [.1, .1, 1, .8], [.1, .1, .8, 1.0]])
    G = correlation_to_graph(corr, names, threshold=0.5)
    assert set(G.edges()) == {("A", "B"), ("C", "D")}
    s = summarise_graph(G)
    assert s["connected_components"] == 2 and s["edges"] == 2
    assert len(s["communities"]) >= 2


def test_graph_input_validation():
    with pytest.raises(ValueError):
        graph_features(_returns(k=2), window=20)
    bad = _returns()
    bad.iloc[5, 0] = np.nan
    with pytest.raises(ValueError):
        graph_features(bad, window=20)
