"""Transparent lexicon sentiment. A baseline that can be inspected word by word.

The lexicon is intentionally small and is NOT a validated financial dictionary.
Any claim based on it must be tested against real, timestamped news.
"""

from __future__ import annotations

import re

POSITIVE = frozenset({
    "beat", "beats", "growth", "gain", "gains", "profit", "profits", "record", "strong",
    "upgrade", "upgraded", "surge", "rally", "outperform", "raised", "raise", "exceeds", "robust",
})
NEGATIVE = frozenset({
    "miss", "misses", "loss", "losses", "decline", "declines", "weak", "downgrade", "downgraded",
    "lawsuit", "fraud", "recall", "cut", "cuts", "plunge", "slump", "warning", "layoffs", "probe",
})
NEGATORS = frozenset({"not", "no", "never", "without"})
_TOKEN = re.compile(r"[a-z]+")


def clean_text(text: str) -> str:
    text = re.sub(r"https?://\S+", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(clean_text(text))


def lexicon_score(text: str, negation_window: int = 3) -> float:
    """Score in [-1, 1]: (positive - negative) / (positive + negative + 1).

    A negator flips the polarity of the next ``negation_window`` sentiment-bearing
    tokens. Each word is scored once. Empty or neutral text scores 0.
    """
    if negation_window < 0:
        raise ValueError("negation_window must be non-negative")
    pos = neg = 0
    window = 0
    for tok in tokenize(text):
        if tok in NEGATORS:
            window = negation_window
            continue
        negated = window > 0
        window = max(window - 1, 0)
        if tok in POSITIVE:
            if negated:
                neg += 1
            else:
                pos += 1
        elif tok in NEGATIVE:
            if negated:
                pos += 1
            else:
                neg += 1
    return (pos - neg) / (pos + neg + 1)
