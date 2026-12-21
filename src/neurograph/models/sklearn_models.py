"""Wrappers that expose scikit-learn estimators through ForecastModel."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone

from neurograph.models.base import ForecastModel


class SklearnForecast(ForecastModel):
    def __init__(self, name: str, estimator: BaseEstimator) -> None:
        self.name = name
        self._template = estimator
        self.model_: BaseEstimator | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> SklearnForecast:
        self.model_ = clone(self._template).fit(X.to_numpy(), y.to_numpy())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Model is not fitted")
        return np.asarray(self.model_.predict(X.to_numpy()), dtype=float)
