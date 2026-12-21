"""Typed, validated access to config/settings.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"


class ConfigError(ValueError):
    """Raised when the settings file is missing or malformed."""


@dataclass(frozen=True)
class MarketSettings:
    default_tickers: tuple[str, ...]
    start_date: str
    end_date: str | None
    interval: str
    provider: str


@dataclass(frozen=True)
class FeatureSettings:
    sma_windows: tuple[int, ...]
    ema_spans: tuple[int, ...]
    volatility_window: int
    trading_days_per_year: int


@dataclass(frozen=True)
class ExperimentSettings:
    initial_train_days: int
    test_window_days: int
    transaction_cost_bps: float
    n_lags: int


@dataclass(frozen=True)
class Settings:
    project_name: str
    project_version: str
    environment: str
    market: MarketSettings
    features: FeatureSettings
    experiment: ExperimentSettings
    random_seed: int
    raw_data_dir: Path
    processed_data_dir: Path
    results_dir: Path


def _require(section: dict[str, Any], key: str, where: str) -> Any:
    if key not in section:
        raise ConfigError(f"Missing key '{key}' in section '{where}'")
    return section[key]


def _positive_int_list(values: Any, name: str) -> tuple[int, ...]:
    if not isinstance(values, list) or not values:
        raise ConfigError(f"'{name}' must be a non-empty list")
    out = tuple(int(v) for v in values)
    if any(v <= 0 for v in out):
        raise ConfigError(f"'{name}' must contain only positive integers")
    return out


def load_settings(path: Path = DEFAULT_SETTINGS_PATH) -> Settings:
    """Load and validate settings. Relative paths resolve against the project root."""
    if not path.exists():
        raise ConfigError(f"Settings file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    project = _require(raw, "project", "root")
    market = _require(raw, "market", "root")
    features = _require(raw, "features", "root")
    experiment = _require(raw, "experiment", "root")
    repro = _require(raw, "reproducibility", "root")
    paths = _require(raw, "paths", "root")

    tickers = tuple(str(t).strip().upper() for t in _require(market, "default_tickers", "market"))
    if not tickers or len(set(tickers)) != len(tickers):
        raise ConfigError("'default_tickers' must be non-empty and contain no duplicates")

    vol_window = int(_require(features, "volatility_window", "features"))
    if vol_window < 2:
        raise ConfigError("'volatility_window' must be at least 2")

    initial_train = int(_require(experiment, "initial_train_days", "experiment"))
    test_window = int(_require(experiment, "test_window_days", "experiment"))
    if initial_train < 60 or test_window < 1:
        raise ConfigError("initial_train_days must be >= 60 and test_window_days >= 1")

    return Settings(
        project_name=str(_require(project, "name", "project")),
        project_version=str(_require(project, "version", "project")),
        environment=str(_require(project, "environment", "project")),
        market=MarketSettings(
            default_tickers=tickers,
            start_date=str(_require(market, "start_date", "market")),
            end_date=market.get("end_date"),
            interval=str(_require(market, "interval", "market")),
            provider=str(_require(market, "provider", "market")),
        ),
        features=FeatureSettings(
            sma_windows=_positive_int_list(_require(features, "sma_windows", "features"), "sma_windows"),
            ema_spans=_positive_int_list(_require(features, "ema_spans", "features"), "ema_spans"),
            volatility_window=vol_window,
            trading_days_per_year=int(_require(features, "trading_days_per_year", "features")),
        ),
        experiment=ExperimentSettings(
            initial_train_days=initial_train,
            test_window_days=test_window,
            transaction_cost_bps=float(_require(experiment, "transaction_cost_bps", "experiment")),
            n_lags=int(_require(experiment, "n_lags", "experiment")),
        ),
        random_seed=int(_require(repro, "random_seed", "reproducibility")),
        raw_data_dir=PROJECT_ROOT / str(_require(paths, "raw_data", "paths")),
        processed_data_dir=PROJECT_ROOT / str(_require(paths, "processed_data", "paths")),
        results_dir=PROJECT_ROOT / str(paths.get("results", "results")),
    )
