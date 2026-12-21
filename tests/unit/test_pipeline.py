import numpy as np
import pandas as pd

from neurograph.data.pipeline import run_pipeline
from tests.conftest import FakeProvider


def test_pipeline_isolates_failures_and_stores_outputs(tmp_path, ohlcv):
    bad = ohlcv.copy()
    bad.iloc[2, bad.columns.get_loc("Close")] = np.nan
    provider = FakeProvider({
        "GOOD": ohlcv,
        "BAD": bad,
        "BROKEN": RuntimeError("provider timeout"),
    })
    outcome = run_pipeline(
        provider, ["GOOD", "BROKEN", "BAD"], "2023-01-01", None, "1d",
        raw_dir=tmp_path / "raw", processed_dir=tmp_path / "proc",
    )
    assert outcome.succeeded == ["GOOD", "BAD"]
    assert outcome.failed == ["BROKEN"]
    good = outcome.results[0]
    assert good.processed_path.exists() and good.raw_path.exists()
    assert "sma_20" in pd.read_parquet(good.processed_path).columns
    bad_result = next(r for r in outcome.results if r.ticker == "BAD")
    assert bad_result.report.rows_with_missing_values == 1


def test_pipeline_fails_ticker_when_nothing_survives(tmp_path, ohlcv):
    all_bad = ohlcv.copy()
    all_bad["Close"] = np.nan
    outcome = run_pipeline(
        FakeProvider({"X": all_bad}), ["X"], "2023-01-01", None, "1d",
        raw_dir=tmp_path / "raw", processed_dir=tmp_path / "proc",
    )
    assert outcome.failed == ["X"]
