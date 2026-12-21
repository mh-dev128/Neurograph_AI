"""How sensitive is the real AAPL strategy to trading costs and slippage?

    python scripts/cost_sensitivity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from neurograph.data.real_sample import load_aapl_ohlcv  # noqa: E402
from neurograph.data.validator import clean_ohlcv  # noqa: E402
from neurograph.evaluation.comparison import evaluate_forecasts, run_walk_forward  # noqa: E402
from neurograph.features.supervised import make_supervised  # noqa: E402
from neurograph.features.technical import build_features  # noqa: E402
from neurograph.models.registry import default_model_factories  # noqa: E402

COSTS = (0.0, 5.0, 20.0, 50.0)
SLIPPAGE = (0.0, 10.0)


def main() -> int:
    feats = build_features(clean_ohlcv(load_aapl_ohlcv()))
    X, y = make_supervised(feats, n_lags=5)
    factories = {k: v for k, v in default_model_factories(seed=42).items() if k in ("ridge", "random_forest")}
    base = run_walk_forward(X, y, factories, initial_train=252, test_window=21, gap=1, cost_bps=0.0)
    rows = []
    for name, o in base.items():
        for cost in COSTS:
            for slip in SLIPPAGE:
                res = evaluate_forecasts(y.loc[o.predictions.index], o.predictions, cost_bps=cost,
                                         slippage_bps=slip)
                rows.append({"model": name, "commission_bps": cost, "slippage_bps": slip,
                             "total_return": res.metrics["total_return"], "sharpe": res.metrics["sharpe"],
                             "turnover_per_day": res.metrics["turnover_per_day"]})
    table = pd.DataFrame(rows)
    out = ROOT / "research" / "cost_sensitivity.md"
    lines = ["# Cost and slippage sensitivity (real AAPL sample)", "",
             "Same forecasts for every row; only the cost assumption changes. Commission and slippage are flat",
             "assumptions. Liquidity-dependent impact is NOT modelled.", "",
             "| Model | Commission (bps) | Slippage (bps) | Total return | Sharpe | Turnover/day |",
             "|---|---|---|---|---|---|"]
    for _, r in table.iterrows():
        lines.append(f"| {r.model} | {r.commission_bps:g} | {r.slippage_bps:g} | "
                     f"{r.total_return * 100:+.1f}% | {r.sharpe:.2f} | {r.turnover_per_day:.2f} |")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(table.round(3).to_string())
    print(f"\nSaved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
