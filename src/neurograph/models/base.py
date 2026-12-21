"""Common interface for every forecasting model in the platform."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class ForecastModel(ABC):
    name: str = "base"

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> ForecastModel:
        """Learn from training data only."""

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return one forecast per row of X."""
