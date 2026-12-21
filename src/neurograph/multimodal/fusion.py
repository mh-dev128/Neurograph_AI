"""Fusion helpers. Fusion only aligns on dates that every source has, so no source is padded."""

from __future__ import annotations

import pandas as pd


def fuse_features(*sources: pd.DataFrame, prefixes: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Concatenate feature frames on their common dates (inner join, no imputation)."""
    if len(sources) < 1:
        raise ValueError("at least one source is required")
    frames = []
    for i, src in enumerate(sources):
        f = src.copy()
        if prefixes is not None:
            f = f.add_prefix(prefixes[i] + "_")
        frames.append(f)
    out = pd.concat(frames, axis=1, join="inner")
    if out.isna().any().any():
        raise ValueError("fused features contain NaN; align or clean the sources first")
    return out


def late_fusion(forecasts: list[pd.Series], weights: list[float] | None = None) -> pd.Series:
    """Weighted average of forecasts from models that share the same dates."""
    if not forecasts:
        raise ValueError("no forecasts supplied")
    idx = forecasts[0].index
    if any(not f.index.equals(idx) for f in forecasts):
        raise ValueError("forecasts must share the same index")
    w = [1.0 / len(forecasts)] * len(forecasts) if weights is None else weights
    if abs(sum(w) - 1.0) > 1e-9 or any(x < 0 for x in w):
        raise ValueError("weights must be non-negative and sum to 1")
    return sum(wi * f for wi, f in zip(w, forecasts))
