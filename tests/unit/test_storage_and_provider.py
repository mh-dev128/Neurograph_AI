import json

import pandas as pd
import pytest

from neurograph.data.provider import DataProviderError, normalize_ohlcv_frame
from neurograph.data.storage import load_dataset, save_dataset, sidecar_path


def test_save_and_load_roundtrip_with_sidecar(tmp_path, ohlcv):
    path = save_dataset(ohlcv, tmp_path / "x.parquet", metadata={"ticker": "TEST"})
    assert sidecar_path(path).exists()
    meta = json.loads(sidecar_path(path).read_text(encoding="utf-8"))
    assert meta["rows"] == len(ohlcv) and meta["ticker"] == "TEST"
    loaded = load_dataset(path)
    pd.testing.assert_frame_equal(loaded, ohlcv, check_freq=False)


def test_checksum_detects_tampering(tmp_path, ohlcv):
    path = save_dataset(ohlcv, tmp_path / "x.parquet")
    save_dataset(ohlcv.iloc[:10], path)  # overwrite file without updating the sidecar
    meta = json.loads(sidecar_path(path).read_text(encoding="utf-8"))
    meta["sha256"] = "0" * 64
    sidecar_path(path).write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        load_dataset(path)


def test_normalize_handles_multiindex_and_timezone(ohlcv):
    raw = ohlcv.copy()
    raw.index = raw.index.tz_localize("America/New_York")
    raw.columns = pd.MultiIndex.from_product([raw.columns, ["AAPL"]])
    out = normalize_ohlcv_frame(raw)
    assert list(out.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert out.index.tz is None
    assert out.index.name == "Date"


def test_normalize_rejects_empty_and_incomplete():
    with pytest.raises(DataProviderError, match="no rows"):
        normalize_ohlcv_frame(pd.DataFrame())
    with pytest.raises(DataProviderError, match="missing columns"):
        normalize_ohlcv_frame(pd.DataFrame({"Close": [1.0]}, index=pd.DatetimeIndex(["2024-01-01"])))
