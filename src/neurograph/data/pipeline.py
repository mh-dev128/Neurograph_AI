"""Orchestrates download -> validate -> clean -> features -> storage per ticker."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from neurograph.data.provider import MarketDataProvider
from neurograph.data.storage import save_dataset
from neurograph.data.validator import ValidationReport, clean_ohlcv, validate_ohlcv
from neurograph.features.technical import build_features

logger = logging.getLogger(__name__)


@dataclass
class TickerResult:
    ticker: str
    status: str  # "ok" or "failed"
    report: ValidationReport | None = None
    raw_path: Path | None = None
    processed_path: Path | None = None
    error: str | None = None
    rows_kept: int = 0


@dataclass
class PipelineResult:
    results: list[TickerResult] = field(default_factory=list)

    @property
    def succeeded(self) -> list[str]:
        return [r.ticker for r in self.results if r.status == "ok"]

    @property
    def failed(self) -> list[str]:
        return [r.ticker for r in self.results if r.status == "failed"]


def run_pipeline(
    provider: MarketDataProvider,
    tickers: list[str],
    start: str,
    end: str | None,
    interval: str,
    raw_dir: Path,
    processed_dir: Path,
    feature_kwargs: dict | None = None,
) -> PipelineResult:
    """Process each ticker independently. One failing ticker never stops the others."""
    feature_kwargs = feature_kwargs or {}
    outcome = PipelineResult()

    for ticker in tickers:
        try:
            raw = provider.fetch_ohlcv(ticker, start, end, interval)
            report = validate_ohlcv(raw, ticker=ticker)
            raw_path = save_dataset(
                raw,
                Path(raw_dir) / f"{ticker}_{interval}.parquet",
                metadata={"ticker": ticker, "source": provider.name, "stage": "raw",
                          "interval": interval, "start": start, "end": end,
                          "retrieved_at_utc": raw.attrs.get("retrieved_at_utc")},
            )
            cleaned = clean_ohlcv(raw)
            if cleaned.empty:
                raise ValueError("No valid rows remain after cleaning")
            features = build_features(cleaned, **feature_kwargs)
            processed_path = save_dataset(
                features,
                Path(processed_dir) / f"{ticker}_{interval}_features.parquet",
                metadata={"ticker": ticker, "source": provider.name, "stage": "processed",
                          "interval": interval, "rows_removed_by_cleaning": len(raw) - len(cleaned),
                          "validation_issues": report.issues},
            )
            logger.info("%s: %d raw rows, %d kept", ticker, len(raw), len(cleaned))
            outcome.results.append(TickerResult(
                ticker=ticker, status="ok", report=report, raw_path=raw_path,
                processed_path=processed_path, rows_kept=len(cleaned)))
        except Exception as exc:  # noqa: BLE001 - isolate failures per ticker, record them, keep going
            logger.error("%s failed: %s", ticker, exc)
            outcome.results.append(TickerResult(ticker=ticker, status="failed", error=str(exc)))

    return outcome
