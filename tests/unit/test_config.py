from pathlib import Path

import pytest

from neurograph.config import ConfigError, load_settings

ROOT = Path(__file__).resolve().parents[2]


def test_default_settings_load_and_match_spec():
    s = load_settings(ROOT / "config" / "settings.yaml")
    assert s.project_name == "NeuroGraph AI"
    assert s.project_version == "0.5.0"
    assert s.market.default_tickers == ("AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "SPY")
    assert s.features.sma_windows == (5, 20)
    assert s.random_seed == 42


def test_missing_file_raises(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_settings(tmp_path / "nope.yaml")


def test_duplicate_tickers_rejected(tmp_path):
    text = (ROOT / "config" / "settings.yaml").read_text(encoding="utf-8")
    bad = text.replace("- MSFT", "- AAPL")
    path = tmp_path / "s.yaml"
    path.write_text(bad, encoding="utf-8")
    with pytest.raises(ConfigError, match="duplicates"):
        load_settings(path)


def test_experiment_section_loaded():
    s = load_settings(ROOT / "config" / "settings.yaml")
    assert s.experiment.initial_train_days == 252
    assert s.experiment.test_window_days == 21
    assert s.experiment.transaction_cost_bps == 5
    assert s.results_dir.name == "results"
