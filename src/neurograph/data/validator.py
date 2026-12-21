"""OHLCV validation and cleaning.

Policy: problems are detected and reported. Missing or invalid observations are
removed, never imputed, so a real zero is never confused with a missing value.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from neurograph.data.schemas import OHLCV_COLUMNS, PRICE_COLUMNS


@dataclass
class ValidationReport:
    ticker: str
    input_rows: int
    duplicate_timestamps: int = 0
    rows_with_missing_values: int = 0
    inconsistent_price_rows: int = 0
    non_positive_price_rows: int = 0
    negative_volume_rows: int = 0
    issues: list[str] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return not self.issues


def _check_structure(df: pd.DataFrame) -> None:
    missing = [c for c in OHLCV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing OHLCV columns: {missing}")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("The index must be a DatetimeIndex")


def _inconsistent_mask(df: pd.DataFrame) -> pd.Series:
    """True where High/Low do not bound Open and Close (only on complete rows)."""
    upper_ok = df["High"] >= df[["Open", "Close", "Low"]].max(axis=1)
    lower_ok = df["Low"] <= df[["Open", "Close", "High"]].min(axis=1)
    complete = df[list(PRICE_COLUMNS)].notna().all(axis=1)
    return ~(upper_ok & lower_ok) & complete


def validate_ohlcv(df: pd.DataFrame, ticker: str = "UNKNOWN") -> ValidationReport:
    """Count and describe every data-quality problem without modifying ``df``."""
    _check_structure(df)
    report = ValidationReport(ticker=ticker, input_rows=len(df))

    report.duplicate_timestamps = int(df.index.duplicated().sum())
    report.rows_with_missing_values = int(df[list(OHLCV_COLUMNS)].isna().any(axis=1).sum())
    report.inconsistent_price_rows = int(_inconsistent_mask(df).sum())
    report.non_positive_price_rows = int((df[list(PRICE_COLUMNS)] <= 0).any(axis=1).sum())
    report.negative_volume_rows = int((df["Volume"] < 0).sum())

    checks = {
        "duplicate_timestamps": report.duplicate_timestamps,
        "rows_with_missing_values": report.rows_with_missing_values,
        "inconsistent_price_rows": report.inconsistent_price_rows,
        "non_positive_price_rows": report.non_positive_price_rows,
        "negative_volume_rows": report.negative_volume_rows,
    }
    report.issues = [f"{name}={count}" for name, count in checks.items() if count > 0]
    return report


def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy: sorted, unique timestamps, no invalid rows."""
    _check_structure(df)
    out = df.sort_index()
    out = out[~out.index.duplicated(keep="first")]
    valid = out[list(OHLCV_COLUMNS)].notna().all(axis=1)
    valid &= (out[list(PRICE_COLUMNS)] > 0).all(axis=1)
    valid &= out["Volume"] >= 0
    valid &= ~_inconsistent_mask(out)
    return out.loc[valid].copy()
