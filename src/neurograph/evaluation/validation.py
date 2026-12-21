"""Walk-forward (expanding-window) splits. Training always precedes testing in time."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np


def walk_forward_splits(
    n: int, initial_train: int, test_size: int, gap: int = 1
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, test_idx) pairs.

    ``gap`` drops the most recent training rows before each test block. With a
    next-day target, the last training target would otherwise reveal the first test
    feature, which is a leak. The default gap of 1 prevents it.
    """
    if test_size < 1 or initial_train < 1 or gap < 0:
        raise ValueError("invalid split parameters")
    start = initial_train
    while start + test_size <= n:
        train_end = start - gap
        if train_end < 1:
            raise ValueError("initial_train is too small for the chosen gap")
        yield np.arange(0, train_end), np.arange(start, start + test_size)
        start += test_size
