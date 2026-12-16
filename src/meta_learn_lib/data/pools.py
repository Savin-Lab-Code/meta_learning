import itertools
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast, overload
import grain
import numpy as np
from plum import dispatch

from ..utility.util import fold_in
from .datasets import Dataset, load


@dataclass(frozen=True)
class Pool: ...


@dataclass(frozen=True)
class Given(Pool):
    arrays: Mapping[str, np.ndarray]


@dataclass(frozen=True)
class Examples(Pool):
    dataset: Dataset
    names: tuple[str, ...]


@dataclass(frozen=True)
class Split:
    of: Pool
    sizes: tuple[int, ...]
    seed: int


@dataclass(frozen=True)
class Part(Pool):
    split: Split
    number: int


@dataclass(frozen=True)
class WithStarts(Pool):
    of: Pool
    along: str
    name: str


def number_of_examples(arrays: Mapping[str, np.ndarray]) -> int:
    return len(next(iter(arrays.values())))


@overload
def dataset_of(kind: Given, root: str, global_seed: int) -> grain.MapDataset[dict[str, np.ndarray]]:
    rows = grain.MapDataset.range(number_of_examples(kind.arrays))
    return rows.map(lambda row: {name: array[row] for name, array in kind.arrays.items()})


@overload
def dataset_of(kind: Examples, root: str, global_seed: int) -> grain.MapDataset[dict[str, np.ndarray]]:
    return load(kind.dataset, root, global_seed).map(lambda example: dict(zip(kind.names, example)))


@overload
def dataset_of(kind: Part, root: str, global_seed: int) -> grain.MapDataset[dict[str, np.ndarray]]:
    edges = tuple(itertools.pairwise(itertools.accumulate(kind.split.sizes, initial=0)))
    start, stop = edges[kind.number]
    seed = fold_in(global_seed, zlib.crc32(b"split"), kind.split.seed)
    return dataset_of(kind.split.of, root, global_seed).shuffle(seed=seed)[start:stop]


@overload
def dataset_of(kind: WithStarts, root: str, global_seed: int) -> grain.MapDataset[dict[str, np.ndarray]]:
    def with_starts(example: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        steps = np.arange(len(example[kind.along]))
        return {**example, kind.name: (steps == 0).astype(np.float32)}

    return dataset_of(kind.of, root, global_seed).map(with_starts)


@overload
def dataset_of(kind: Pool, root: str, global_seed: int) -> grain.MapDataset[dict[str, np.ndarray]]:
    raise TypeError(f"no dataset for {type(kind).__name__}")


@dispatch
def dataset_of(kind: Pool, root: str, global_seed: int) -> grain.MapDataset[dict[str, np.ndarray]]:
    raise TypeError(f"no dataset for {type(kind).__name__}")


@overload
def read(kind: Given, root: str, global_seed: int) -> dict[str, np.ndarray]:
    return dict(kind.arrays)


@overload
def read(kind: Pool, root: str, global_seed: int) -> dict[str, np.ndarray]:
    examples = dataset_of(kind, root, global_seed)
    return cast(dict[str, np.ndarray], examples.batch(len(examples))[0])


@dispatch
def read(kind: Pool, root: str, global_seed: int) -> dict[str, np.ndarray]:
    raise TypeError(f"no reader for {type(kind).__name__}")
