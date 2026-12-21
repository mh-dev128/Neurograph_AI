"""Command-line entry point: download, validate, clean and store market data.

Examples (PowerShell, from the project root):
    python scripts/download_data.py
    python scripts/download_data.py --tickers AAPL MSFT --start 2020-01-01
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from neurograph.config import load_settings
from neurograph.data.pipeline import run_pipeline
from neurograph.data.provider import YahooFinanceProvider
from neurograph.utils.logging import setup_logging
from neurograph.utils.reproducibility import set_global_seed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and process market data.")
    parser.add_argument("--tickers", nargs="+", help="Override the default tickers")
    parser.add_argument("--start", help="Start date YYYY-MM-DD")
    parser.add_argument("--end", help="End date YYYY-MM-DD (default: today)")
    parser.add_argument("--interval", help="Bar interval, e.g. 1d")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(logging.INFO)
    settings = load_settings()
    set_global_seed(settings.random_seed)

    tickers = [t.upper() for t in args.tickers] if args.tickers else list(settings.market.default_tickers)
    outcome = run_pipeline(
        provider=YahooFinanceProvider(),
        tickers=tickers,
        start=args.start or settings.market.start_date,
        end=args.end or settings.market.end_date,
        interval=args.interval or settings.market.interval,
        raw_dir=settings.raw_data_dir,
        processed_dir=settings.processed_data_dir,
        feature_kwargs=dict(
            sma_windows=settings.features.sma_windows,
            ema_spans=settings.features.ema_spans,
            volatility_window=settings.features.volatility_window,
            trading_days_per_year=settings.features.trading_days_per_year,
        ),
    )
    print(f"Succeeded: {outcome.succeeded}")
    print(f"Failed:    {outcome.failed}")
    return 0 if not outcome.failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
