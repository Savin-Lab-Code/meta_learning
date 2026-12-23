import math
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import overload
import numpy as np
from plum import dispatch

from ..utility.util import fold_in
from .datasets import Column, Dataset, in_ram, load, when_needed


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
class ExamplesWhenNeeded(Pool):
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
    of: Examples | ExamplesWhenNeeded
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
class Leaf[T]:
    value: T


@dataclass(frozen=True)
class Branch[T]:
    count: int
    member: Callable[[int], "Leaf[T] | Branch[T]"]


type Tree[T] = Leaf[T] | Branch[T]
type Rows = dict[str, Column]
type Parts = dict[str, Rows]


def mapped[T, U](tree: Tree[T], change: Callable[[T], U]) -> Tree[U]:
    match tree:
        case Leaf(value):
            return Leaf(value=change(value))
        case Branch(count, member):
            return Branch(count=count, member=lambda place: mapped(member(place), change))


def count_of(rows: Rows) -> int:
    return next(iter(rows.values())).count


def picked(rows: Rows, numbers: np.ndarray) -> Rows:
    return {field: column.pick(numbers) for field, column in rows.items()}


def every_example(column: Column) -> np.ndarray:
    pieces = np.array_split(np.arange(column.count), math.ceil(column.count / 10_000))
    return np.concatenate([column.examples(piece) for piece in pieces])


@overload
def tree_of(pool: Given, root: str, global_seed: int) -> Leaf | Branch:
    return Leaf(value={"": {field: in_ram(array) for field, array in pool.arrays.items()}})


@overload
def tree_of(pool: Examples, root: str, global_seed: int) -> Leaf | Branch:
    columns = load(pool.dataset, root, global_seed)
    return Leaf(value={"": {name: in_ram(every_example(column)) for name, column in zip(pool.names, columns)}})


@overload
def tree_of(pool: ExamplesWhenNeeded, root: str, global_seed: int) -> Leaf | Branch:
    return Leaf(value={"": dict(zip(pool.names, load(pool.dataset, root, global_seed)))})


@overload
def tree_of(pool: WithStarts, root: str, global_seed: int) -> Leaf | Branch:
    def with_starts(rows: Rows) -> Rows:
        length, *_ = rows[pool.along].shape

        def starts(rows: np.ndarray, steps: np.ndarray) -> np.ndarray:
            return (steps == 0).astype(np.float32)

        column = when_needed(
            count=count_of(rows),
            shape=(length,),
            dtype=np.dtype(np.float32),
            examples=lambda rows: starts(rows, np.tile(np.arange(length), (len(rows), 1))),
            windows=starts,
        )
        return {**rows, pool.name: column}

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
            pieces = {name: np.array_split(rng.permutation(count_of(rows)), pool.count) for name, rows in parts.items()}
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
        replace(pool.of.dataset, **{field: int(values[place]) for field, values in drawn.items()})
        for place in range(pool.count)
    ]
    tasks = [tree_of(replace(pool.of, dataset=dataset), root, global_seed) for dataset in datasets]
    return Branch(count=pool.count, member=tasks.__getitem__)


@overload
def tree_of(pool: Episodes, root: str, global_seed: int) -> Leaf | Branch:
    match tree_of(pool.of, root, global_seed):
        case Leaf(parts) if len(parts) == 1:
            (rows,) = parts.values()
        case _:
            raise ValueError("episodes are drawn from a pool of examples that is not split")
    labels = every_example(rows[pool.label])
    classes = np.unique(labels)
    rows_of = {value: np.flatnonzero(labels == value) for value in classes}
    renumbered = np.repeat(np.arange(pool.ways), pool.shots).astype(labels.dtype)
    seed = fold_in(global_seed, zlib.crc32(b"episodes"), pool.seed)

    def episode(place: int) -> Tree[Parts]:
        rng = np.random.default_rng(fold_in(seed, place))
        ways = rng.choice(classes, size=pool.ways, replace=False)
        numbers = np.concatenate([rng.choice(rows_of[value], size=pool.shots, replace=False) for value in ways])
        return Leaf(value={"": {**picked(rows, numbers), pool.label: in_ram(renumbered)}})

    return Branch(count=pool.count, member=episode)


@overload
def tree_of(pool: Split, root: str, global_seed: int) -> Leaf | Branch:
    def seeded[T](tree: Tree[T], seed: int) -> Tree[tuple[int, T]]:
        match tree:
            case Leaf(value):
                return Leaf(value=(seed, value))
            case Branch(count, member):
                return Branch(count=count, member=lambda place: seeded(member(place), fold_in(seed, place)))

    def cut_into_parts(rows: Rows, seed: int) -> Parts:
        order = np.random.default_rng(seed).permutation(count_of(rows))
        match pool.cut:
            case AnyRows():
                classes = [order]
            case EachClass(label):
                labels = every_example(rows[label])
                classes = [order[labels[order] == value] for value in np.unique(labels)]
        if too_few := [len(found) for found in classes if len(found) < sum(pool.parts.values())]:
            raise ValueError(f"a pool has {too_few} examples to cut, too few for parts of sizes {dict(pool.parts)}")
        pieces = [np.split(found, np.cumsum(list(pool.parts.values()))) for found in classes]
        return {name: picked(rows, np.concatenate(found)) for name, *found in zip(pool.parts, *pieces)}

    def cut_leaf(seed_and_parts: tuple[int, Parts]) -> Parts:
        seed, parts = seed_and_parts
        return {
            name + inner: rows for name, uncut in parts.items() for inner, rows in cut_into_parts(uncut, seed).items()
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
