"""FastAPI service. Read-only results, a forecast endpoint and monitoring summaries.

Run:  uvicorn neurograph.api.app:app --port 8000   (from the project root, with src on PYTHONPATH)
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from neurograph import __version__
from neurograph.config import load_settings
from neurograph.data.resolve import resolve_ohlcv
from neurograph.data.validator import clean_ohlcv
from neurograph.features.supervised import build_feature_matrix, make_supervised
from neurograph.features.technical import build_features
from neurograph.models.baselines import ZeroReturnModel
from neurograph.models.registry import default_model_factories
from neurograph.monitoring.prediction_log import PredictionLog
from neurograph.monitoring.reconcile import reconcile_ticker

ROOT = Path(__file__).resolve().parents[3]
MAX_DATA_AGE_DAYS = 5
RESULTS_DIR = ROOT / "results"
LOG_PATH = ROOT / "data" / "monitoring" / "predictions.sqlite"
DEVELOPER = "Mohammad Hossein"
DISCLAIMER = "Research output only. Not investment advice."

def utc_now() -> datetime:
    """Current time. Separated so tests can pin the issue time."""
    return datetime.now(timezone.utc)


app = FastAPI(title="NeuroGraph AI API", version=__version__,
              description=f"Developed by {DEVELOPER}. {DISCLAIMER}")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__, "developer": DEVELOPER}


@app.get("/results/{name}")
def results(name: str) -> dict:
    path = RESULTS_DIR / f"{name}.json"
    if not path.exists() or path.parent != RESULTS_DIR:
        raise HTTPException(status_code=404, detail="result not found")
    return json.loads(path.read_text(encoding="utf-8"))


def _data_for(ticker: str) -> tuple[pd.DataFrame, str]:
    try:
        return resolve_ohlcv(ticker, load_settings().raw_data_dir, load_settings().market.interval)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/forecast/{ticker}")
def forecast(ticker: str, model: str = Query("ridge", pattern="^(ridge|linear_regression|zero_return)$")) -> dict:
    """Next-business-day forecast from the freshest local data. Refused when that data is stale."""
    ticker = ticker.upper()
    raw, source = _data_for(ticker)
    feats = build_features(clean_ohlcv(raw))
    X_train, y_train = make_supervised(feats, n_lags=5)
    X_now = build_feature_matrix(feats, n_lags=5).iloc[[-1]]
    if model == "zero_return":
        estimator = ZeroReturnModel().fit(X_train, y_train)
    else:
        estimator = default_model_factories(seed=42)[model]().fit(X_train, y_train)
    value = float(estimator.predict(X_now)[0])
    issued = utc_now()
    close_day = X_now.index[0]
    target = (close_day + pd.offsets.BDay(1)).date()
    if (issued.date() - close_day.date()).days > MAX_DATA_AGE_DAYS:
        raise HTTPException(status_code=409, detail=(
            f"local data ({source}) ends on {close_day.date().isoformat()}, which is too old for a live forecast. "
            "Refresh the data with scripts/download_data.py before forecasting."))
    if issued.date() >= target:
        raise HTTPException(status_code=409, detail="forecast would be issued after its target day")
    with PredictionLog(LOG_PATH) as log:
        log.record(ticker, model, target, value, issued_at=issued, source="live")
    return {"ticker": ticker, "model": model, "data_source": source,
            "issued_from_close_of": close_day.date().isoformat(),
            "target_date": target.isoformat(), "forecast_log_return": value,
            "forecast_pct": float(np.expm1(value) * 100), "disclaimer": DISCLAIMER}


@app.post("/reconcile/{ticker}")
def reconcile(ticker: str) -> dict:
    """Attach realised outcomes for every logged forecast whose target day is now in the data."""
    ticker = ticker.upper()
    raw, source = _data_for(ticker)
    counts = reconcile_ticker(LOG_PATH, ticker, raw)
    return {"ticker": ticker, "data_source": source, **counts}


@app.get("/monitoring/{ticker}")
def monitoring(ticker: str, model: str = "ridge") -> dict:
    with PredictionLog(LOG_PATH) as log:
        return {"ticker": ticker.upper(), "model": model, **log.summary(ticker.upper(), model)}
