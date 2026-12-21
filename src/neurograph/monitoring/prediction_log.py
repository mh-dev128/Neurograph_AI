"""SQLite log of forecasts, reconciled later with realised outcomes.

Anti-leakage rule: a forecast must be issued strictly before the trading day it predicts.
Each row is tagged 'live' (issued when the system ran) or 'backtest' (reconstructed from history).
"""

from __future__ import annotations

import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from neurograph.evaluation.metrics import directional_accuracy


class PredictionLog:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS predictions (
                 ticker TEXT NOT NULL, model TEXT NOT NULL, target_date TEXT NOT NULL,
                 forecast REAL NOT NULL, issued_at TEXT NOT NULL, source TEXT NOT NULL,
                 realised REAL, reconciled_at TEXT,
                 PRIMARY KEY (ticker, model, target_date))"""
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> PredictionLog:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def record(self, ticker: str, model: str, target_date: date, forecast: float,
               issued_at: datetime, source: str = "live") -> None:
        if source not in {"live", "backtest"}:
            raise ValueError("source must be 'live' or 'backtest'")
        if issued_at.tzinfo is None:
            issued_at = issued_at.replace(tzinfo=timezone.utc)
        if issued_at.date() >= target_date:
            raise ValueError("a forecast must be issued before the day it predicts")
        self._conn.execute(
            "INSERT OR REPLACE INTO predictions (ticker, model, target_date, forecast, issued_at, source) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (ticker, model, target_date.isoformat(), float(forecast), issued_at.isoformat(), source),
        )
        self._conn.commit()

    def reconcile(self, ticker: str, realised: pd.Series) -> int:
        """Attach realised outcomes (indexed by target date). Returns the number updated."""
        now = datetime.now(timezone.utc).isoformat()
        updated = 0
        for ts, value in realised.dropna().items():
            cur = self._conn.execute(
                "UPDATE predictions SET realised=?, reconciled_at=? "
                "WHERE ticker=? AND target_date=? AND realised IS NULL",
                (float(value), now, ticker, pd.Timestamp(ts).date().isoformat()),
            )
            updated += cur.rowcount
        self._conn.commit()
        return updated

    def frame(self, ticker: str, model: str | None = None) -> pd.DataFrame:
        q = "SELECT * FROM predictions WHERE ticker=?"
        params: list = [ticker]
        if model is not None:
            q += " AND model=?"
            params.append(model)
        df = pd.read_sql_query(q + " ORDER BY target_date", self._conn, params=params)
        df["target_date"] = pd.to_datetime(df["target_date"])
        return df

    def summary(self, ticker: str, model: str) -> dict[str, float | int]:
        df = self.frame(ticker, model).dropna(subset=["realised"])
        if df.empty:
            return {"reconciled": 0}
        err = df["forecast"] - df["realised"]
        return {
            "reconciled": int(len(df)),
            "mae": float(np.mean(np.abs(err))),
            "directional_accuracy": directional_accuracy(df["realised"].to_numpy(), df["forecast"].to_numpy()),
            "mean_forecast": float(df["forecast"].mean()),
            "mean_realised": float(df["realised"].mean()),
        }
