import pandas as pd

from neurograph.data.real_sample import load_aapl_ohlcv, load_multi_asset_closes
from neurograph.data.validator import validate_ohlcv


def test_aapl_sample_is_real_ohlcv_and_clean():
    df = load_aapl_ohlcv()
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert df.index.is_monotonic_increasing and df.index.is_unique
    assert df.index.min() == pd.Timestamp("2015-02-17")
    assert validate_ohlcv(df, "AAPL").is_clean


def test_multi_asset_sample_has_expected_assets_and_no_gaps_in_columns():
    closes = load_multi_asset_closes()
    assert list(closes.columns) == ["MSFT", "IBM", "SBUX", "AAPL", "GSPC"]
    assert closes.index.is_monotonic_increasing
    assert closes.notna().all().all()
    assert (closes > 0).all().all()
