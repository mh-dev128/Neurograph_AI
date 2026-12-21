"""Turn timestamped news into one causal sentiment value per trading day.

Rules that prevent leakage:
- An article is usable on a trading day only if it was published before that day's close.
  Articles published after the close are assigned to the next trading day.
- Articles retrieved before they were published are rejected as inconsistent.
- Duplicate texts (after normalisation) are counted once, at their first publication.
- Features for day t use only articles assigned to t or earlier.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, time

import numpy as np
import pandas as pd

from neurograph.nlp.sentiment import clean_text, lexicon_score


@dataclass(frozen=True)
class NewsItem:
    item_id: str
    published_at: datetime
    retrieved_at: datetime
    text: str
    source: str = "unknown"


def _text_key(text: str) -> str:
    return hashlib.sha256(clean_text(text).encode("utf-8")).hexdigest()


def assign_trading_day(published_at: datetime, trading_days: pd.DatetimeIndex, close: time) -> pd.Timestamp | None:
    """Trading day on which the article first becomes usable, or None if after the last day."""
    day = pd.Timestamp(published_at.date())
    if published_at.time() < close and day in trading_days:
        return day
    pos = trading_days.searchsorted(day, side="right")
    return trading_days[pos] if pos < len(trading_days) else None


def daily_sentiment(
    items: list[NewsItem],
    trading_days: pd.DatetimeIndex,
    close: time = time(16, 0),
) -> tuple[pd.Series, dict[str, int]]:
    """Mean lexicon sentiment per trading day, plus counts of what was kept or rejected."""
    stats = {"input": len(items), "rejected_retrieved_before_published": 0,
             "duplicates": 0, "unassigned": 0, "used": 0}
    seen: set[str] = set()
    buckets: dict[pd.Timestamp, list[float]] = {}
    for item in sorted(items, key=lambda it: it.published_at):
        if item.retrieved_at < item.published_at:
            stats["rejected_retrieved_before_published"] += 1
            continue
        key = _text_key(item.text)
        if key in seen:
            stats["duplicates"] += 1
            continue
        seen.add(key)
        day = assign_trading_day(item.published_at, trading_days, close)
        if day is None:
            stats["unassigned"] += 1
            continue
        buckets.setdefault(day, []).append(lexicon_score(item.text))
        stats["used"] += 1
    series = pd.Series({d: float(np.mean(v)) for d, v in buckets.items()}, dtype=float)
    series = series.reindex(trading_days)
    series.index.name = "Date"
    return series, stats
