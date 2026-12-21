"""Naive benchmarks. Any serious model must beat these first."""

from __future__ import annotations

import numpy as np
import pandas as pd

from neurograph.models.base import ForecastModel


class ZeroReturnModel(ForecastModel):
    """Predicts no price change. The strategy built on it stays in cash."""

    name = "zero_return"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> ZeroReturnModel:
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(X))


class HistoricalMeanModel(ForecastModel):
    """Predicts the mean training return for every day."""

    name = "historical_mean"

    def __init__(self) -> None:
        self.mean_: float | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> HistoricalMeanModel:
        if len(y) == 0:
            raise ValueError("Cannot fit on empty data")
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("Model is not fitted")
        return np.full(len(X), self.mean_)
