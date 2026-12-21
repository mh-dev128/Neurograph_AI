"""Run the walk-forward model comparison and save a reproducible result bundle.

    python scripts/run_experiment.py --ticker AAPL
    python scripts/run_experiment.py --ticker AAPL --synthetic
    python scripts/run_experiment.py --ticker AAPL --synthetic --deep
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from neurograph.config import load_settings
from neurograph.data.loader import (
    SOURCE_REAL,
    SOURCE_SYNTHETIC,
    load_market_data,
)
from neurograph.experiments.runner import run_experiment
from neurograph.utils.logging import setup_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--synthetic", action="store_true", help="Use the synthetic control")
    parser.add_argument("--deep", action="store_true", help="Include LSTM and Transformer (needs PyTorch)")
    args = parser.parse_args(argv)
    setup_logging()

    s = load_settings()
    source = SOURCE_SYNTHETIC if args.synthetic else SOURCE_REAL
    raw, label = load_market_data(args.ticker.upper(), source, s.raw_data_dir,
                                  s.market.interval, s.random_seed)
    report = run_experiment(
        raw, label=label, seed=s.random_seed,
        initial_train=s.experiment.initial_train_days,
        test_window=s.experiment.test_window_days,
        cost_bps=s.experiment.transaction_cost_bps,
        n_lags=s.experiment.n_lags,
        sma_windows=s.features.sma_windows, ema_spans=s.features.ema_spans,
        volatility_window=s.features.volatility_window,
        trading_days=s.features.trading_days_per_year,
        include_deep=args.deep,
    )

    s.results_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.ticker.upper()}_{'synthetic' if args.synthetic else 'real'}"
    out = {"created_at_utc": datetime.now(UTC).isoformat(),
           "config": report.config, "data_source": label,
           "results": report.table.round(6).replace({float("nan"): None}).to_dict(orient="index")}
    (s.results_dir / f"{stem}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(report.table.round(4).to_string())
    print(f"\nSaved: {s.results_dir / (stem + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
