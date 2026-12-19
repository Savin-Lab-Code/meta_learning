# Windows: for an example that is longer than what the program reads in one go,
# like a 100,000-step stream read 16 steps at a time.

import math
from collections.abc import Mapping
import numpy as np


def window_count(lengths: Mapping[str, int], pool: Mapping[str, np.ndarray]) -> int:
    """How many windows one example gives: its number of time steps over the window length, rounded up.
    Every input of one data stream must give the same number.
    """
    counts = {field: math.ceil(pool[field].shape[1] / length) for field, length in lengths.items()}
    if len(set(counts.values())) > 1:
        raise ValueError(f"fields of one data stream cut into different numbers of windows: {counts}")
    return max(counts.values(), default=1)


def in_windows(
    whole_batches: Mapping[str, np.ndarray],
    batch: int,
    windows: int,
    lengths: Mapping[str, int],
    padding: Mapping[str, float],
) -> dict[str, np.ndarray]:
    """Cut every example of one epoch into windows of time steps.
    The rows come out batch by batch: window 0 of each batch member, then window 1, and so on,
    so the same example stays at the same place in the batch from one window to the next.
    """

    def cut_into_windows(sequences: np.ndarray, length: int, blank: float) -> np.ndarray:
        """An input with time inside: fill the tail with blanks, then split along time."""
        steps_to_fill = windows * length - sequences.shape[1]
        fill = np.full((len(sequences), steps_to_fill, *sequences.shape[2:]), blank, sequences.dtype)
        whole_windows = np.concatenate([sequences, fill], axis=1)
        batches = whole_windows.reshape(-1, batch, *whole_windows.shape[1:])
        return np.concatenate([window for one_batch in batches for window in np.split(one_batch, windows, axis=1)])

    def same_in_every_window(examples: np.ndarray) -> np.ndarray:
        """An input with no time inside: repeat it once for every window."""
        batches = examples.reshape(-1, batch, *examples.shape[1:])
        return np.concatenate([one_batch for one_batch in batches for window in range(windows)])

    return {
        field: cut_into_windows(examples, lengths[field], padding[field])
        if field in lengths
        else same_in_every_window(examples)
        for field, examples in whole_batches.items()
    }
