import itertools
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import overload
import numpy as np
from plum import dispatch

from ..utility.util import fold_in
from .datasets import Dataset
from .pools import Examples, Pool, number_of_examples, read


@dataclass(frozen=True)
class Tasks: ...


@dataclass(frozen=True)
class Listed(Tasks):
    members: tuple[Pool | Tasks, ...]


@dataclass(frozen=True)
class EachPart(Tasks):
    whole: Pool | Tasks
    parts: int
    seed: int


@dataclass(frozen=True)
class Drawn(Tasks):
    dataset: Dataset
    names: tuple[str, ...]
    count: int
    whole_numbers: Mapping[str, tuple[int, int]]
    seed: int


@dataclass(frozen=True)
class Episodes(Tasks):
    pool: Pool
    label: str
    ways: int
    shots: int
    count: int
    seed: int


@dataclass(frozen=True)
class AnyRows: ...


@dataclass(frozen=True)
class EachClass:
    label: str


@dataclass(frozen=True)
class EachSplit:
    tasks: Tasks
    sizes: tuple[int, ...]
    cut: AnyRows | EachClass
    seed: int


@dataclass(frozen=True)
class PartOfEach(Tasks):
    split: EachSplit
    number: int


@dataclass(frozen=True)
class Leaf:
    arrays: dict[str, np.ndarray]


@dataclass(frozen=True)
class Branch:
    count: int
    member: Callable[[int], "Leaf | Branch"]


type TaskTree = Leaf | Branch


def depth_of(tree: TaskTree) -> int:
    match tree:
        case Leaf():
            return 0
        case Branch(member=member):
            return 1 + depth_of(member(0))


def first_leaf(tree: TaskTree) -> Leaf:
    match tree:
        case Leaf():
            return tree
        case Branch(member=member):
            return first_leaf(member(0))


@overload
def tree_of(kind: Pool, root: str, global_seed: int) -> Leaf | Branch:
    return Leaf(read(kind, root, global_seed))


@overload
def tree_of(kind: Listed, root: str, global_seed: int) -> Leaf | Branch:
    members = [tree_of(found, root, global_seed) for found in kind.members]
    return Branch(count=len(members), member=members.__getitem__)


@overload
def tree_of(kind: EachPart, root: str, global_seed: int) -> Leaf | Branch:
    rng = np.random.default_rng(fold_in(global_seed, zlib.crc32(b"each part"), kind.seed))
    match tree_of(kind.whole, root, global_seed):
        case Leaf(arrays):
            pieces = np.array_split(rng.permutation(number_of_examples(arrays)), kind.parts)
            tasks = [Leaf({name: array[piece] for name, array in arrays.items()}) for piece in pieces]
            return Branch(count=kind.parts, member=tasks.__getitem__)
        case Branch(count, member):

            def group(piece: np.ndarray) -> Branch:
                return Branch(count=len(piece), member=lambda place: member(int(piece[place])))

            groups = [group(piece) for piece in np.array_split(rng.permutation(count), kind.parts)]
            return Branch(count=kind.parts, member=groups.__getitem__)


@overload
def tree_of(kind: Drawn, root: str, global_seed: int) -> Leaf | Branch:
    rng = np.random.default_rng(fold_in(global_seed, zlib.crc32(b"drawn"), kind.seed))
    drawn = {field: rng.integers(low, high + 1, size=kind.count) for field, (low, high) in kind.whole_numbers.items()}
    datasets = [
        replace(kind.dataset, **{field: int(values[place]) for field, values in drawn.items()})
        for place in range(kind.count)
    ]
    tasks = [Leaf(read(Examples(dataset=dataset, names=kind.names), root, global_seed)) for dataset in datasets]
    return Branch(count=kind.count, member=tasks.__getitem__)


@overload
def tree_of(kind: Episodes, root: str, global_seed: int) -> Leaf | Branch:
    arrays = read(kind.pool, root, global_seed)
    labels = arrays[kind.label]
    classes = np.unique(labels)
    rows_of = {value: np.flatnonzero(labels == value) for value in classes}
    seed = fold_in(global_seed, zlib.crc32(b"episodes"), kind.seed)

    def episode(place: int) -> TaskTree:
        rng = np.random.default_rng(fold_in(seed, place))
        picked = rng.choice(classes, size=kind.ways, replace=False)
        rows = np.concatenate([rng.choice(rows_of[value], size=kind.shots, replace=False) for value in picked])
        renumbered = np.repeat(np.arange(kind.ways), kind.shots).astype(labels.dtype)
        return Leaf({**{name: array[rows] for name, array in arrays.items()}, kind.label: renumbered})

    return Branch(count=kind.count, member=episode)


@overload
def tree_of(kind: PartOfEach, root: str, global_seed: int) -> Leaf | Branch:
    split = kind.split
    start, stop = tuple(itertools.pairwise(itertools.accumulate(split.sizes, initial=0)))[kind.number]

    def part(node: TaskTree, seed: int) -> TaskTree:
        match node:
            case Leaf(arrays):
                match split.cut:
                    case AnyRows():
                        groups = [np.arange(number_of_examples(arrays))]
                    case EachClass(label):
                        groups = [np.flatnonzero(arrays[label] == value) for value in np.unique(arrays[label])]
                rng = np.random.default_rng(seed)
                orders = [rng.permutation(group) for group in groups]
                if too_few := [len(order) for order in orders if stop > len(order)]:
                    raise ValueError(f"a task has {too_few} examples to cut, too few for parts of sizes {split.sizes}")
                rows = np.concatenate([order[start:stop] for order in orders])
                return Leaf({name: array[rows] for name, array in arrays.items()})
            case Branch(count, member):
                return Branch(count=count, member=lambda place: part(member(place), fold_in(seed, place)))

    seed = fold_in(global_seed, zlib.crc32(b"each split"), split.seed)
    return part(tree_of(split.tasks, root, global_seed), seed)


@overload
def tree_of(kind: Pool | Tasks, root: str, global_seed: int) -> Leaf | Branch:
    raise TypeError(f"no tasks for {type(kind).__name__}")


@dispatch
def tree_of(kind: Pool | Tasks, root: str, global_seed: int) -> Leaf | Branch:
    raise TypeError(f"no tasks for {type(kind).__name__}")
