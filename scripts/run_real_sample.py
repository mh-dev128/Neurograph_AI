"""Run the full model comparison on the real AAPL sample and save the result bundle.

    python scripts/run_real_sample.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from neurograph.config import load_settings  # noqa: E402
from neurograph.data.real_sample import load_aapl_ohlcv  # noqa: E402
from neurograph.experiments.runner import run_experiment  # noqa: E402
from neurograph.utils.logging import setup_logging  # noqa: E402


def main() -> int:
    setup_logging()
    s = load_settings()
    raw = load_aapl_ohlcv()
    report = run_experiment(
        raw, label="AAPL real sample (2015-02 to 2017-02)", seed=s.random_seed,
        initial_train=s.experiment.initial_train_days, test_window=s.experiment.test_window_days,
        cost_bps=s.experiment.transaction_cost_bps, n_lags=s.experiment.n_lags,
        sma_windows=s.features.sma_windows, ema_spans=s.features.ema_spans,
        volatility_window=s.features.volatility_window, trading_days=s.features.trading_days_per_year,
        include_deep=True,
    )
    s.results_dir.mkdir(parents=True, exist_ok=True)
    out = s.results_dir / "AAPL_real_sample.json"
    out.write_text(json.dumps({
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": report.config,
        "data_source": "real sample: data/sample/aapl_ohlcv_2015_2017.csv (see PROVENANCE.md)",
        "results": report.table.round(6).replace({float("nan"): None}).to_dict(orient="index"),
    }, indent=2), encoding="utf-8")
    print(report.table.round(4).to_string())
    print(f"\nSaved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
