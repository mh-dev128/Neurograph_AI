from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from neurograph.monitoring.drift import drift_report, psi
from neurograph.monitoring.prediction_log import PredictionLog


def test_prediction_log_enforces_no_same_day_or_future_issue(tmp_path):
    with PredictionLog(tmp_path / "p.sqlite") as log:
        with pytest.raises(ValueError, match="issued before"):
            log.record("AAPL", "ridge", date(2024, 1, 5), 0.01,
                       issued_at=datetime(2024, 1, 5, 16, tzinfo=timezone.utc))
        log.record("AAPL", "ridge", date(2024, 1, 5), 0.01,
                   issued_at=datetime(2024, 1, 4, 21, tzinfo=timezone.utc))


def test_prediction_log_reconciles_and_summarises(tmp_path):
    with PredictionLog(tmp_path / "p.sqlite") as log:
        for d, f in [(5, 0.02), (6, -0.01), (7, 0.03)]:
            log.record("AAPL", "ridge", date(2024, 1, d), f,
                       issued_at=datetime(2024, 1, d - 1, 21, tzinfo=timezone.utc), source="backtest")
        realised = pd.Series([0.01, 0.00, -0.02],
                             index=pd.DatetimeIndex(["2024-01-05", "2024-01-06", "2024-01-07"]))
        assert log.reconcile("AAPL", realised) == 3
        s = log.summary("AAPL", "ridge")
        assert s["reconciled"] == 3
        assert s["directional_accuracy"] == pytest.approx(1 / 3)
        # reconciling again must not change anything
        assert log.reconcile("AAPL", realised) == 0


def test_prediction_log_rejects_unknown_source(tmp_path):
    with PredictionLog(tmp_path / "p.sqlite") as log:
        with pytest.raises(ValueError):
            log.record("A", "m", date(2024, 1, 5), 0.0,
                       issued_at=datetime(2024, 1, 4, tzinfo=timezone.utc), source="guess")


def test_psi_is_zero_for_identical_and_large_for_shifted():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.standard_normal(2000))
    assert psi(ref, ref) == pytest.approx(0.0, abs=1e-6)
    assert psi(ref, ref + 3.0) > 0.25


def test_drift_report_flags_shifted_feature():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"a": rng.standard_normal(1500), "b": rng.standard_normal(1500)})
    cur = pd.DataFrame({"a": rng.standard_normal(1500), "b": rng.standard_normal(1500) + 2.0})
    rep = drift_report(ref, cur)
    assert rep.loc["b", "status"] == "major shift"
    assert rep.loc["a", "status"] == "stable"


def test_api_health_and_missing_results(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from neurograph.api import app as api
    client = TestClient(api.app)
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["developer"] == "Mohammad Hossein"
    assert client.get("/results/does_not_exist").status_code == 404
    assert client.get("/results/..%2Fsecret").status_code == 404


def test_api_refuses_stale_data_for_live_forecast(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from neurograph.api import app as api
    monkeypatch.setattr(api, "LOG_PATH", tmp_path / "live.sqlite")
    client = TestClient(api.app)
    r = client.get("/forecast/AAPL", params={"model": "ridge"})  # real clock, sample ends in 2017
    assert r.status_code == 409 and "too old" in r.json()["detail"]
    with PredictionLog(tmp_path / "live.sqlite") as log:
        assert len(log.frame("AAPL", "ridge")) == 0  # nothing is logged for a past day


def test_api_forecast_logs_when_data_is_current(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from neurograph.api import app as api
    monkeypatch.setattr(api, "LOG_PATH", tmp_path / "live.sqlite")
    monkeypatch.setattr(api, "utc_now", lambda: datetime(2017, 2, 16, 21, 0, tzinfo=timezone.utc))
    client = TestClient(api.app)
    r = client.get("/forecast/AAPL", params={"model": "ridge"})
    assert r.status_code == 200
    body = r.json()
    assert body["issued_from_close_of"] == "2017-02-16"
    assert body["target_date"] == "2017-02-17"  # Thursday close -> Friday
    assert "Not investment advice" in body["disclaimer"]
    with PredictionLog(tmp_path / "live.sqlite") as log:
        assert len(log.frame("AAPL", "ridge")) == 1
    assert client.get("/forecast/MSFT").status_code == 404
    assert client.get("/forecast/AAPL", params={"model": "bad"}).status_code == 422


def test_reconcile_attaches_realised_next_day_return(tmp_path):
    from neurograph.data.real_sample import load_aapl_ohlcv
    from neurograph.monitoring.reconcile import reconcile_ticker, realised_returns
    raw = load_aapl_ohlcv()
    r = realised_returns(raw)
    day = pd.Timestamp("2016-06-01")
    with PredictionLog(tmp_path / "r.sqlite") as log:
        log.record("AAPL", "ridge", day.date(), 0.001,
                   issued_at=datetime(2016, 5, 31, 21, tzinfo=timezone.utc))
    counts = reconcile_ticker(tmp_path / "r.sqlite", "AAPL", raw)
    assert counts["updated"] == 1 and counts["pending_after"] == 0
    with PredictionLog(tmp_path / "r.sqlite") as log:
        row = log.frame("AAPL", "ridge").iloc[0]
        assert np.isclose(row["realised"], r.loc[day])


def test_pending_forecast_stays_pending_until_data_arrives(tmp_path):
    from neurograph.data.real_sample import load_aapl_ohlcv
    from neurograph.monitoring.reconcile import reconcile_ticker
    with PredictionLog(tmp_path / "r.sqlite") as log:
        log.record("AAPL", "ridge", date(2030, 1, 2), 0.001,
                   issued_at=datetime(2030, 1, 1, 21, tzinfo=timezone.utc))
    counts = reconcile_ticker(tmp_path / "r.sqlite", "AAPL", load_aapl_ohlcv())
    assert counts["updated"] == 0 and counts["pending_after"] == 1


def test_resolve_prefers_downloaded_then_sample(tmp_path):
    from neurograph.data.resolve import resolve_ohlcv
    import pytest as _pt
    raw, label = resolve_ohlcv("AAPL", tmp_path)
    assert "sample" in label and len(raw) > 400
    with _pt.raises(FileNotFoundError):
        resolve_ohlcv("MSFT", tmp_path)
