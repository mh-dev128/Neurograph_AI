"""Attach realised outcomes to logged live forecasts.

    python scripts/reconcile.py --ticker AAPL
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from neurograph.config import load_settings  # noqa: E402
from neurograph.data.resolve import resolve_ohlcv  # noqa: E402
from neurograph.monitoring.reconcile import reconcile_ticker  # noqa: E402

LOG = Path(__file__).resolve().parents[1] / "data" / "monitoring" / "predictions.sqlite"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", required=True)
    args = parser.parse_args(argv)
    s = load_settings()
    ohlcv, label = resolve_ohlcv(args.ticker, s.raw_data_dir, s.market.interval)
    counts = reconcile_ticker(LOG, args.ticker.upper(), ohlcv)
    print(f"Data: {label}. Updated {counts['updated']} forecasts; "
          f"{counts['pending_after']} still pending (their target day is not in the data yet).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
