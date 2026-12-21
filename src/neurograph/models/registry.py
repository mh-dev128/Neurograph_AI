"""Single place that defines which models take part in an experiment."""

from __future__ import annotations

from collections.abc import Callable

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from neurograph.models.base import ForecastModel
from neurograph.models.baselines import HistoricalMeanModel, ZeroReturnModel
from neurograph.models.sklearn_models import SklearnForecast


def default_model_factories(seed: int) -> dict[str, Callable[[], ForecastModel]]:
    """Factories rather than instances: each walk-forward fold gets a fresh model."""
    return {
        "zero_return": ZeroReturnModel,
        "historical_mean": HistoricalMeanModel,
        "linear_regression": lambda: SklearnForecast("linear_regression", LinearRegression()),
        "ridge": lambda: SklearnForecast(
            "ridge", make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        ),
        "random_forest": lambda: SklearnForecast(
            "random_forest",
            RandomForestRegressor(
                n_estimators=100, max_depth=4, min_samples_leaf=20,
                random_state=seed, n_jobs=1,
            ),
        ),
    }


def available_factories(seed: int, include_deep: bool = False) -> dict[str, Callable[[], ForecastModel]]:
    """Classical models always; deep models only when requested (they need PyTorch)."""
    factories = default_model_factories(seed)
    if include_deep:
        from neurograph.models.deep import default_deep_factories
        factories.update(default_deep_factories(seed))
    return factories
