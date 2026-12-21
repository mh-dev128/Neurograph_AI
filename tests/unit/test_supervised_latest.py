import pandas as pd

from neurograph.features.supervised import build_feature_matrix, make_supervised
from neurograph.features.technical import build_features


def test_feature_matrix_keeps_latest_row_for_forecasting(ohlcv):
    f = build_features(ohlcv)
    X = build_feature_matrix(f, n_lags=5)
    X_sup, y = make_supervised(f, n_lags=5)
    assert X.index[-1] == f.index[-1]          # latest close is available for prediction
    assert X_sup.index[-1] < f.index[-1]       # supervised rows need the next day's return
    pd.testing.assert_frame_equal(X.loc[X_sup.index], X_sup)
