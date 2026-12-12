import math
from collections.abc import Mapping
import numpy as np

from ..environment.layout import Axis, Layout, Mapped, Scanned


def window_lengths(
    asked: Mapping[str, Layout],
    axes: tuple[Axis, ...],
    pool: Mapping[str, np.ndarray],
) -> dict[str, int]:
    def read_by(walked: Axis, steps: int) -> int:
        match walked:
            case Scanned(length):
                return length
            case Mapped(size) if size == steps:
                return size
            case Mapped(size):
                raise ValueError(f"an example with {steps} steps walks a batch axis of {size}; only a scan is cut")

    inside_one_example = {field: found.axes[len(axes) :] for field, found in asked.items()}
    return {
        field: read_by(walked[0], pool[field].shape[1]) for field, walked in inside_one_example.items() if walked
    }


def window_count(lengths: Mapping[str, int], pool: Mapping[str, np.ndarray]) -> int:
    counts = {field: math.ceil(pool[field].shape[1] / length) for field, length in lengths.items()}
    if len(set(counts.values())) > 1:
        raise ValueError(f"fields of one feed cut into different numbers of windows: {counts}")
    return max(counts.values(), default=1)


def in_windows(
    whole_batches: Mapping[str, np.ndarray],
    batch: int,
    windows: int,
    lengths: Mapping[str, int],
    padding: Mapping[str, float],
) -> dict[str, np.ndarray]:
    def cut_into_windows(sequences: np.ndarray, length: int, blank: float) -> np.ndarray:
        steps_to_fill = windows * length - sequences.shape[1]
        fill = np.full((len(sequences), steps_to_fill, *sequences.shape[2:]), blank, sequences.dtype)
        whole_windows = np.concatenate([sequences, fill], axis=1)
        batches = whole_windows.reshape(-1, batch, *whole_windows.shape[1:])
        return np.concatenate([window for one_batch in batches for window in np.split(one_batch, windows, axis=1)])

    def same_in_every_window(examples: np.ndarray) -> np.ndarray:
        batches = examples.reshape(-1, batch, *examples.shape[1:])
        return np.concatenate([one_batch for one_batch in batches for window in range(windows)])

    return {
        field: cut_into_windows(examples, lengths[field], padding[field])
        if field in lengths
        else same_in_every_window(examples)
        for field, examples in whole_batches.items()
    }
