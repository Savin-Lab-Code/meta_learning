import math
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import cast, overload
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
class ExamplesOnDisk(Pool):
    dataset: Dataset
    names: tuple[str, ...]


@dataclass(frozen=True)
class WithStarts(Pool):
    of: Pool
    along: str
    name: str


@dataclass(frozen=True)
class Listed(Pool):
    members: tuple[Pool, ...]


@dataclass(frozen=True)
class Groups(Pool):
    of: Pool
    count: int
    seed: int


@dataclass(frozen=True)
class Drawn(Pool):
    dataset: Dataset
    names: tuple[str, ...]
    count: int
    whole_numbers: Mapping[str, tuple[int, int]]
    seed: int


@dataclass(frozen=True)
class Episodes(Pool):
    of: Pool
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
class Split(Pool):
    of: Pool
    parts: Mapping[str, int]
    cut: AnyRows | EachClass
    seed: int


@dataclass(frozen=True)
class Part(Pool):
    split: Split
    name: str


@dataclass(frozen=True)
class Rows:
    count: int
    shapes: Mapping[str, tuple[int, ...]]
    read: Callable[[np.ndarray], dict[str, np.ndarray]]


@dataclass(frozen=True)
class Leaf[T]:
    value: T


@dataclass(frozen=True)
class Branch[T]:
    count: int
    member: Callable[[int], "Leaf[T] | Branch[T]"]


type Tree[T] = Leaf[T] | Branch[T]
type Parts = dict[str, Rows]


def mapped[T, U](tree: Tree[T], change: Callable[[T], U]) -> Tree[U]:
    match tree:
        case Leaf(value):
            return Leaf(value=change(value))
        case Branch(count, member):
            return Branch(count=count, member=lambda place: mapped(member(place), change))


def seeded[T](tree: Tree[T], seed: int) -> Tree[tuple[int, T]]:
    match tree:
        case Leaf(value):
            return Leaf(value=(seed, value))
        case Branch(count, member):
            return Branch(count=count, member=lambda place: seeded(member(place), fold_in(seed, place)))


def first_leaf[T](tree: Tree[T]) -> T:
    match tree:
        case Leaf(value):
            return value
        case Branch(member=member):
            return first_leaf(member(0))


def in_memory(arrays: Mapping[str, np.ndarray]) -> Rows:
    return Rows(
        count=len(next(iter(arrays.values()))),
        shapes={field: array.shape[1:] for field, array in arrays.items()},
        read=lambda wanted: {field: array[wanted] for field, array in arrays.items()},
    )


def picked(rows: Rows, numbers: np.ndarray) -> Rows:
    return replace(rows, count=len(numbers), read=lambda wanted: rows.read(numbers[wanted]))


def column(rows: Rows, field: str) -> np.ndarray:
    pieces = np.array_split(np.arange(rows.count), math.ceil(rows.count / 1_000))
    return np.concatenate([rows.read(piece)[field] for piece in pieces])


def cut_into_parts(rows: Rows, split: Split, seed: int) -> Parts:
    order = np.random.default_rng(seed).permutation(rows.count)
    match split.cut:
        case AnyRows():
            classes = [order]
        case EachClass(label):
            labels = column(rows, label)
            classes = [order[labels[order] == value] for value in np.unique(labels)]
    if too_few := [len(found) for found in classes if len(found) < sum(split.parts.values())]:
        raise ValueError(f"a pool has {too_few} examples to cut, too few for parts of sizes {dict(split.parts)}")
    pieces = [np.split(found, np.cumsum(list(split.parts.values()))) for found in classes]
    return {name: picked(rows, np.concatenate(found)) for name, *found in zip(split.parts, *pieces)}


@overload
def tree_of(pool: Given, root: str, global_seed: int) -> Leaf | Branch:
    return Leaf(value={"": in_memory(pool.arrays)})


@overload
def tree_of(pool: Examples, root: str, global_seed: int) -> Leaf | Branch:
    examples = load(pool.dataset, root, global_seed)
    arrays = cast(tuple[np.ndarray, ...], examples.batch(len(examples))[0])
    return Leaf(value={"": in_memory(dict(zip(pool.names, arrays)))})


@overload
def tree_of(pool: ExamplesOnDisk, root: str, global_seed: int) -> Leaf | Branch:
    examples = load(pool.dataset, root, global_seed)

    def read(wanted: np.ndarray) -> dict[str, np.ndarray]:
        fields = zip(*(examples[row] for row in wanted.tolist()))
        return {name: np.stack(values) for name, values in zip(pool.names, fields)}

    shapes = {name: value.shape for name, value in zip(pool.names, examples[0])}
    return Leaf(value={"": Rows(count=len(examples), shapes=shapes, read=read)})


@overload
def tree_of(pool: WithStarts, root: str, global_seed: int) -> Leaf | Branch:
    def with_starts(rows: Rows) -> Rows:
        steps, *_ = rows.shapes[pool.along]
        starts = (np.arange(steps) == 0).astype(np.float32)
        return Rows(
            count=rows.count,
            shapes={**rows.shapes, pool.name: starts.shape},
            read=lambda wanted: {**rows.read(wanted), pool.name: np.tile(starts, (len(wanted), 1))},
        )

    return mapped(
        tree_of(pool.of, root, global_seed),
        lambda parts: {name: with_starts(rows) for name, rows in parts.items()},
    )


@overload
def tree_of(pool: Listed, root: str, global_seed: int) -> Leaf | Branch:
    members = [tree_of(found, root, global_seed) for found in pool.members]
    return Branch(count=len(members), member=members.__getitem__)


@overload
def tree_of(pool: Groups, root: str, global_seed: int) -> Leaf | Branch:
    rng = np.random.default_rng(fold_in(global_seed, zlib.crc32(b"each part"), pool.seed))
    match tree_of(pool.of, root, global_seed):
        case Leaf(parts):
            pieces = {name: np.array_split(rng.permutation(rows.count), pool.count) for name, rows in parts.items()}
            tasks = [
                Leaf(value={name: picked(rows, pieces[name][task]) for name, rows in parts.items()})
                for task in range(pool.count)
            ]
            return Branch(count=pool.count, member=tasks.__getitem__)
        case Branch(count, member):

            def group(piece: np.ndarray) -> Branch:
                return Branch(count=len(piece), member=lambda place: member(int(piece[place])))

            groups = [group(piece) for piece in np.array_split(rng.permutation(count), pool.count)]
            return Branch(count=pool.count, member=groups.__getitem__)


@overload
def tree_of(pool: Drawn, root: str, global_seed: int) -> Leaf | Branch:
    rng = np.random.default_rng(fold_in(global_seed, zlib.crc32(b"drawn"), pool.seed))
    drawn = {field: rng.integers(low, high + 1, size=pool.count) for field, (low, high) in pool.whole_numbers.items()}
    datasets = [
        replace(pool.dataset, **{field: int(values[place]) for field, values in drawn.items()})
        for place in range(pool.count)
    ]
    tasks = [tree_of(Examples(dataset=dataset, names=pool.names), root, global_seed) for dataset in datasets]
    return Branch(count=pool.count, member=tasks.__getitem__)


@overload
def tree_of(pool: Episodes, root: str, global_seed: int) -> Leaf | Branch:
    match tree_of(pool.of, root, global_seed):
        case Leaf(parts) if len(parts) == 1:
            (rows,) = parts.values()
        case _:
            raise ValueError("episodes are drawn from a pool of examples that is not split")
    labels = column(rows, pool.label)
    classes = np.unique(labels)
    rows_of = {value: np.flatnonzero(labels == value) for value in classes}
    renumbered = np.repeat(np.arange(pool.ways), pool.shots).astype(labels.dtype)
    seed = fold_in(global_seed, zlib.crc32(b"episodes"), pool.seed)

    def episode(place: int) -> Tree[Parts]:
        rng = np.random.default_rng(fold_in(seed, place))
        ways = rng.choice(classes, size=pool.ways, replace=False)
        numbers = np.concatenate([rng.choice(rows_of[value], size=pool.shots, replace=False) for value in ways])
        chosen = picked(rows, numbers)
        return Leaf(
            value={
                "": replace(chosen, read=lambda wanted: {**chosen.read(wanted), pool.label: renumbered[wanted]}),
            }
        )

    return Branch(count=pool.count, member=episode)


@overload
def tree_of(pool: Split, root: str, global_seed: int) -> Leaf | Branch:
    def cut_leaf(seed_and_parts: tuple[int, Parts]) -> Parts:
        seed, parts = seed_and_parts
        return {
            name + inner: rows
            for name, uncut in parts.items()
            for inner, rows in cut_into_parts(uncut, pool, seed).items()
        }

    seed = fold_in(global_seed, zlib.crc32(b"split"), pool.seed)
    return mapped(seeded(tree_of(pool.of, root, global_seed), seed), cut_leaf)


@overload
def tree_of(pool: Part, root: str, global_seed: int) -> Leaf | Branch:
    match tree_of(pool.split, root, global_seed):
        case Leaf(parts):
            return Leaf(value={"": parts[pool.name]})
        case Branch():
            raise ValueError(
                f"{pool.name} is one part of a split of tasks; read the split itself, so every part gets the same tasks"
            )


@overload
def tree_of(pool: Pool, root: str, global_seed: int) -> Leaf | Branch:
    raise TypeError(f"no pool for {type(pool).__name__}")


@dispatch
def tree_of(pool: Pool, root: str, global_seed: int) -> Leaf | Branch:
    raise TypeError(f"no pool for {type(pool).__name__}")
