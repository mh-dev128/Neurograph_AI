"""Feature ablation: does each information source add out-of-sample value?

Each feature set is evaluated with the same walk-forward folds, models and costs, so any
difference comes from the features, not from the protocol.
"""

from __future__ import annotations

import pandas as pd

from neurograph.data.validator import clean_ohlcv
from neurograph.evaluation.comparison import run_walk_forward
from neurograph.features.supervised import make_supervised
from neurograph.features.technical import build_features
from neurograph.graph.features import graph_features
from neurograph.models.registry import default_model_factories


def run_feature_ablation(
    universe: dict[str, pd.DataFrame],
    target: str,
    *,
    seed: int,
    initial_train: int,
    test_window: int,
    cost_bps: float,
    n_lags: int,
    graph_window: int,
    graph_threshold: float,
    trading_days: int,
    sentiment: pd.Series | None = None,
    model_names: tuple[str, ...] = ("ridge", "random_forest"),
) -> pd.DataFrame:
    if target not in universe:
        raise ValueError(f"target {target} is not in the universe")
    if len(universe) < 3:
        raise ValueError("ablation needs at least three assets for graph features")

    clean = {t: clean_ohlcv(df) for t, df in universe.items()}
    feats = build_features(clean[target], trading_days_per_year=trading_days)
    X_price, y = make_supervised(feats, n_lags=n_lags)

    returns = pd.concat({t: build_features(df, trading_days_per_year=trading_days)["log_return"]
                         for t, df in clean.items()}, axis=1).dropna()
    gf = graph_features(returns, window=graph_window, threshold=graph_threshold)

    sets: dict[str, pd.DataFrame] = {"price": X_price}
    common = X_price.index.intersection(gf.index)
    sets["price+graph"] = pd.concat([X_price.loc[common], gf.loc[common]], axis=1)
    if sentiment is not None:
        s = sentiment.reindex(common).rename("news_sentiment")
        sets["price+graph+news"] = pd.concat([sets["price+graph"].loc[common], s.loc[common]], axis=1).dropna()

    factories = {k: v for k, v in default_model_factories(seed).items() if k in model_names}
    rows = []
    for set_name, X in sets.items():
        idx = X.index.intersection(y.index)
        Xs, ys = X.loc[idx], y.loc[idx]
        outcomes = run_walk_forward(Xs, ys, factories, initial_train, test_window,
                                    gap=1, cost_bps=cost_bps, trading_days=trading_days)
        for model_name, o in outcomes.items():
            rows.append({"feature_set": set_name, "model": model_name,
                         "n_features": Xs.shape[1], **o.metrics})
    return pd.DataFrame(rows).set_index(["feature_set", "model"])
