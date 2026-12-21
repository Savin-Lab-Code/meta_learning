import math
from collections.abc import Mapping
import numpy as np


def window_count(lengths: Mapping[str, int], pool: Mapping[str, np.ndarray]) -> int:
    counts = {field: math.ceil(pool[field].shape[1] / length) for field, length in lengths.items()}
    if len(set(counts.values())) > 1:
        raise ValueError(f"inputs read together cut into different numbers of windows: {counts}")
    return max(counts.values(), default=1)


def in_windows(
    epoch: Mapping[str, np.ndarray],
    lanes: int,
    windows: int,
    lengths: Mapping[str, int],
    padding: Mapping[str, float],
) -> dict[str, np.ndarray]:
    def cut_into_windows(sequences: np.ndarray, length: int, blank: float) -> np.ndarray:
        steps_to_fill = windows * length - sequences.shape[1]
        fill = np.full((len(sequences), steps_to_fill, *sequences.shape[2:]), blank, sequences.dtype)
        whole_windows = np.concatenate([sequences, fill], axis=1)
        rounds = whole_windows.reshape(-1, lanes, *whole_windows.shape[1:])
        return np.concatenate([window for one_round in rounds for window in np.split(one_round, windows, axis=1)])

    def same_in_every_window(examples: np.ndarray) -> np.ndarray:
        rounds = examples.reshape(-1, lanes, *examples.shape[1:])
        return np.concatenate([one_round for one_round in rounds for window in range(windows)])

    return {
        field: cut_into_windows(examples, lengths[field], padding[field])
        if field in lengths
        else same_in_every_window(examples)
        for field, examples in epoch.items()
    }
