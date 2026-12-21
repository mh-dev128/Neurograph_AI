"""Monthly gold forecasting on a real close-only series, with the same walk-forward protocol.

    python scripts/run_gold_monthly.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from neurograph.evaluation.comparison import run_walk_forward  # noqa: E402
from neurograph.evaluation.metrics import block_bootstrap_sharpe_ci  # noqa: E402
from neurograph.models.registry import default_model_factories  # noqa: E402

FILE = ROOT / "data" / "sample" / "gold_monthly_1833_present.csv"
START = "1990-01"
LAGS = 6


def build_gold_xy() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    raw = pd.read_csv(FILE)
    price = pd.Series(raw["Price"].astype(float).to_numpy(), index=pd.PeriodIndex(raw["Date"], freq="M"))
    price = price[price.index >= pd.Period(START, freq="M")]
    price.index = price.index.to_timestamp(how="end").normalize()
    r = np.log(price).diff()
    X = pd.DataFrame({f"ret_lag_{k}": r.shift(k) for k in range(1, LAGS + 1)})
    X["vol_12"] = r.rolling(12).std(ddof=1)
    X["momentum_12"] = np.log(price) - np.log(price.shift(12))
    y = r.shift(-1).rename("target_next_month_log_return")
    valid = X.notna().all(axis=1) & y.notna()
    return X[valid], y[valid], price


def main() -> int:
    X, y, _ = build_gold_xy()
    factories = {k: v for k, v in default_model_factories(seed=42).items()
                 if k in ("zero_return", "historical_mean", "linear_regression", "ridge")}
    outcomes = run_walk_forward(X, y, factories, initial_train=120, test_window=12,
                                gap=1, cost_bps=10.0, trading_days=12)
    rows = {name: {k: (None if (isinstance(v, float) and not np.isfinite(v)) else round(float(v), 6))
                   for k, v in o.metrics.items()} for name, o in outcomes.items()}
    span = f"{X.index.min().date()} to {X.index.max().date()}"
    oos = next(iter(outcomes.values())).predictions.index
    y_oos = y.loc[oos]
    bh = np.exp(y_oos.cumsum())
    lo, hi = block_bootstrap_sharpe_ci(y_oos, trading_days=12)
    rows["buy_and_hold"] = {"directional_accuracy": None, "total_return": round(float(bh.iloc[-1] - 1.0), 6),
                            "sharpe": round(float(y_oos.mean() / y_oos.std(ddof=1) * np.sqrt(12)), 6),
                            "mae": None, "sharpe_ci_low": round(lo, 6), "sharpe_ci_high": round(hi, 6)}
    for name, o in outcomes.items():
        ci = block_bootstrap_sharpe_ci(o.strategy_log_returns, trading_days=12)
        rows[name]["sharpe_ci_low"], rows[name]["sharpe_ci_high"] = round(ci[0], 6), round(ci[1], 6)
    out = ROOT / "results" / "gold_monthly.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"created_at_utc": datetime.now(timezone.utc).isoformat(),
                               "data": "gold monthly close, datasets/gold-prices", "span": span,
                               "cost_bps": 10.0, "results": rows}, indent=2), encoding="utf-8")
    cols = ["directional_accuracy", "total_return", "sharpe", "sharpe_ci_low", "sharpe_ci_high", "mae"]
    print(pd.DataFrame(rows).T[cols].astype(float).round(3).to_string())
    print(f"\nSpan: {span}. Saved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
