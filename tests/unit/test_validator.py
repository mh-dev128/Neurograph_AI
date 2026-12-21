import numpy as np
import pandas as pd
import pytest

from neurograph.data.validator import clean_ohlcv, validate_ohlcv


def test_valid_data_is_clean(ohlcv):
    report = validate_ohlcv(ohlcv, "TEST")
    assert report.is_clean
    assert report.input_rows == 120


def test_detects_each_problem_type(ohlcv):
    bad = ohlcv.copy()
    bad.iloc[3, bad.columns.get_loc("Close")] = np.nan              # missing
    bad.iloc[5, bad.columns.get_loc("High")] = 1.0                   # inconsistent
    bad.iloc[7, bad.columns.get_loc("Volume")] = -10                 # negative volume
    bad.iloc[9, bad.columns.get_loc("Low")] = 0.0                    # non-positive price
    bad = pd.concat([bad, bad.iloc[[10]]]).sort_index()              # duplicate timestamp
    report = validate_ohlcv(bad, "TEST")
    assert report.rows_with_missing_values == 1
    assert report.inconsistent_price_rows >= 1
    assert report.negative_volume_rows == 1
    assert report.non_positive_price_rows == 1
    assert report.duplicate_timestamps == 1
    assert not report.is_clean


def test_clean_removes_invalid_rows_without_imputing(ohlcv):
    bad = ohlcv.copy()
    bad.iloc[3, bad.columns.get_loc("Close")] = np.nan
    bad.iloc[7, bad.columns.get_loc("Volume")] = -1
    cleaned = clean_ohlcv(bad)
    assert len(cleaned) == len(ohlcv) - 2
    assert cleaned.isna().sum().sum() == 0
    assert (cleaned["Volume"] >= 0).all()


def test_zero_volume_is_a_real_value_not_missing(ohlcv):
    z = ohlcv.copy()
    z.iloc[4, z.columns.get_loc("Volume")] = 0.0
    assert len(clean_ohlcv(z)) == len(ohlcv)


def test_missing_columns_raise(ohlcv):
    with pytest.raises(ValueError, match="Missing OHLCV"):
        validate_ohlcv(ohlcv.drop(columns=["Volume"]))


def test_non_datetime_index_raises(ohlcv):
    with pytest.raises(ValueError, match="DatetimeIndex"):
        validate_ohlcv(ohlcv.reset_index(drop=True))
