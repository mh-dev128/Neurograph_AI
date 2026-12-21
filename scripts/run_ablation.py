"""Feature ablation on a multi-asset universe.

    python scripts/run_ablation.py --target AAPL --synthetic
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from neurograph.config import load_settings
from neurograph.data.synthetic import generate_synthetic_universe
from neurograph.experiments.ablation import run_feature_ablation
from neurograph.utils.logging import setup_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True)
    parser.add_argument("--synthetic", action="store_true", required=True,
                        help="Only the synthetic universe is supported in this environment")
    args = parser.parse_args(argv)
    setup_logging()
    s = load_settings()
    universe = generate_synthetic_universe(list(s.market.default_tickers), n_days=1500,
                                           seed=s.random_seed)
    table = run_feature_ablation(
        universe, args.target.upper(), seed=s.random_seed,
        initial_train=s.experiment.initial_train_days, test_window=s.experiment.test_window_days,
        cost_bps=s.experiment.transaction_cost_bps, n_lags=s.experiment.n_lags,
        graph_window=60, graph_threshold=0.3, trading_days=s.features.trading_days_per_year,
    )
    s.results_dir.mkdir(parents=True, exist_ok=True)
    out = s.results_dir / f"ablation_{args.target.upper()}_synthetic.json"
    out.write_text(json.dumps({"target": args.target.upper(), "seed": s.random_seed,
                               "results": table.round(6).reset_index().to_dict(orient="records")},
                              indent=2, default=str), encoding="utf-8")
    print(table.round(4).to_string())
    print(f"\nSaved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
