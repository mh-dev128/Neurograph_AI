"""Scheduled retraining. Re-runs the experiment on the newest data and keeps a dated history.

    python scripts/retrain.py --ticker AAPL

Schedule it (Windows Task Scheduler, weekly) as described in docs/operations.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from neurograph.config import load_settings  # noqa: E402
from neurograph.data.loader import SOURCE_REAL, load_market_data  # noqa: E402
from neurograph.experiments.runner import run_experiment  # noqa: E402
from neurograph.monitoring.reconcile import reconcile_ticker  # noqa: E402
from neurograph.utils.logging import setup_logging  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", required=True)
    args = parser.parse_args(argv)
    setup_logging()
    s = load_settings()
    raw, label = load_market_data(args.ticker.upper(), SOURCE_REAL, s.raw_data_dir,
                                  s.market.interval, s.random_seed)
    last = raw.index.max().date().isoformat()
    report = run_experiment(
        raw, label=label, seed=s.random_seed, initial_train=s.experiment.initial_train_days,
        test_window=s.experiment.test_window_days, cost_bps=s.experiment.transaction_cost_bps,
        n_lags=s.experiment.n_lags, sma_windows=s.features.sma_windows, ema_spans=s.features.ema_spans,
        volatility_window=s.features.volatility_window, trading_days=s.features.trading_days_per_year,
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    history = s.results_dir / "history"
    history.mkdir(parents=True, exist_ok=True)
    out = history / f"{args.ticker.upper()}_{stamp}.json"
    out.write_text(json.dumps({
        "retrained_at_utc": datetime.now(timezone.utc).isoformat(), "data_last_date": last,
        "config": report.config, "data_source": label,
        "results": report.table.round(6).replace({float("nan"): None}).to_dict(orient="index"),
    }, indent=2), encoding="utf-8")
    log_path = Path(__file__).resolve().parents[1] / "data" / "monitoring" / "predictions.sqlite"
    counts = reconcile_ticker(log_path, args.ticker.upper(), raw)
    print(f"Retrained on data up to {last}. Saved: {out}")
    print(f"Reconciled forecasts: {counts['updated']} updated, {counts['pending_after']} pending.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
