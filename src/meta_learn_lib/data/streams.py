import itertools
import math
import zlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import cast
import grain
import jax.numpy as jnp
import numpy as np
from pyrsistent import pmap

from ..environment.env import Env
from ..environment.layout import Axis, Layout, Mapped, Scanned, extent
from ..lib_types import DATA
from ..utility.util import fold_in
from .pools import Pool, number_of_examples
from .tasks import Branch, Leaf, Tasks, TaskTree, depth_of, first_leaf, tree_of
from .windows import in_windows, window_count


@dataclass(frozen=True)
class Shared: ...


@dataclass(frozen=True)
class Pinned: ...


@dataclass(frozen=True)
class Picking:
    who: Shared | Pinned
    stay: int


@dataclass(frozen=True)
class FromRun: ...


@dataclass(frozen=True)
class Fixed:
    seed: int


@dataclass(frozen=True)
class DataStream[P: Pool | Tasks]:
    pool: P
    prefix: str
    shuffle: bool
    padding: Mapping[str, float]
    picking: tuple[Picking, ...]
    seed: FromRun | Fixed


@dataclass(frozen=True)
class Tick: ...


@dataclass(frozen=True)
class Lane: ...


@dataclass(frozen=True)
class Time: ...


type Kind = Tick | Lane | Time


@dataclass(frozen=True)
class Reading:
    asked: Mapping[str, Layout]
    kinds: Mapping[str, tuple[Kind, ...]]
    ticks: int
    lanes: int
    lengths: Mapping[str, int]


LAID_OUT = (Tick(), Lane(), Time())


def kinds_of(asked: Layout, examples: np.ndarray) -> tuple[Kind, ...]:
    time_left = examples.ndim - 1 - len(asked.shape)
    inside_out: list[Kind] = []
    for axis in reversed(asked.axes):
        match axis:
            case Mapped():
                inside_out.append(Lane())
            case Scanned(level=0) if time_left > 0:
                inside_out.append(Time())
                time_left = time_left - 1
            case Scanned():
                inside_out.append(Tick())
    if time_left > 0:
        raise ValueError(f"an example has {time_left} more axes of time than the program scans through")
    return tuple(reversed(inside_out))


def sizes(axes: tuple[Axis, ...], kinds: tuple[Kind, ...], kind: Kind) -> tuple[int, ...]:
    return tuple(extent(axis) for axis, found in zip(axes, kinds) if found == kind)


def in_program_order(laid_out: np.ndarray, kinds: tuple[Kind, ...]) -> np.ndarray:
    places = tuple(range(len(kinds)))
    where_they_go = tuple(place for kind in LAID_OUT for place, found in zip(places, kinds) if found == kind)
    return np.moveaxis(laid_out, places, where_they_go)


def reading_of(asked: Mapping[str, Layout], kinds: Mapping[str, tuple[Kind, ...]], level: int) -> Reading:
    kept = {
        field: Layout(shape=found.shape, axes=tuple(axis for axis in found.axes if axis.level == level), level=level)
        for field, found in asked.items()
    }
    kept_kinds = {
        field: tuple(kind for axis, kind in zip(found.axes, kinds[field]) if axis.level == level)
        for field, found in asked.items()
    }
    some_field = next(iter(kept))
    return Reading(
        asked=kept,
        kinds=kept_kinds,
        ticks=math.prod(sizes(kept[some_field].axes, kept_kinds[some_field], Tick())),
        lanes=math.prod(sizes(kept[some_field].axes, kept_kinds[some_field], Lane())),
        lengths={
            field: sizes(found.axes, kept_kinds[field], Time())[0]
            for field, found in kept.items()
            if Time() in kept_kinds[field]
        },
    )


def shaped(reading: Reading, field: str, rows: np.ndarray) -> np.ndarray:
    found, kinds = reading.asked[field], reading.kinds[field]
    ticks, lanes = sizes(found.axes, kinds, Tick()), sizes(found.axes, kinds, Lane())
    laid_out = rows.reshape(ticks + lanes + rows.shape[1:])
    return in_program_order(laid_out, kinds)


def pass_order(count: int, lanes: int, shuffle: bool, seed: int) -> np.ndarray:
    order = np.random.default_rng(seed).permutation(count) if shuffle else np.arange(count)
    blanks = math.ceil(count / lanes) * lanes - count
    return np.concatenate([order, np.full(blanks, -1)])


def taken(pool: Mapping[str, np.ndarray], order: np.ndarray, padding: Mapping[str, float]) -> dict[str, np.ndarray]:
    def rows_of(field: str, examples: np.ndarray) -> np.ndarray:
        rows = examples[np.maximum(order, 0)]
        rows[order < 0] = padding[field]
        return rows

    return {field: rows_of(field, examples) for field, examples in pool.items()}


def one_epoch(
    pool: Mapping[str, np.ndarray],
    lanes: int,
    shuffle: bool,
    padding: Mapping[str, float],
    seed: int,
) -> dict[str, np.ndarray]:
    return taken(pool, pass_order(number_of_examples(pool), lanes, shuffle, seed), padding)


def one_pass(
    pool: Mapping[str, np.ndarray],
    reading: Reading,
    shuffle: bool,
    padding: Mapping[str, float],
    seed: int,
) -> dict[str, np.ndarray]:
    windows = window_count(reading.lengths, pool)
    epoch = one_epoch(pool, reading.lanes, shuffle, padding, seed)
    return in_windows(epoch, reading.lanes, windows, reading.lengths, padding)


def example_stream(
    stream: DataStream,
    pool: Mapping[str, np.ndarray],
    reading: Reading,
    seed: int,
) -> grain.IterDataset[dict[str, np.ndarray]]:
    passes = (
        grain.MapDataset.source([pool])
        .repeat()
        .map_with_index(
            lambda number, whole: one_pass(whole, reading, stream.shuffle, stream.padding, fold_in(seed, number))
        )
    )
    in_order = passes.to_iter_dataset(grain.ReadOptions(num_threads=0, prefetch_buffer_size=0))
    calls = grain.experimental.RebatchIterDataset(in_order, batch_size=reading.ticks * reading.lanes)
    return calls.map(
        lambda call: {stream.prefix + field: shaped(reading, field, call[field]) for field in reading.asked}
    )


def fresh_call(
    pool: Mapping[str, np.ndarray],
    reading: Reading,
    shuffle: bool,
    padding: Mapping[str, float],
    seed: int,
) -> dict[str, np.ndarray]:
    windows = window_count(reading.lengths, pool)
    needed = math.ceil(reading.ticks / windows) * reading.lanes
    orders = (
        pass_order(number_of_examples(pool), reading.lanes, shuffle, fold_in(seed, number))
        for number in itertools.count()
    )
    order = np.fromiter(itertools.islice(itertools.chain.from_iterable(orders), needed), dtype=np.int64)
    rows = in_windows(taken(pool, order, padding), reading.lanes, windows, reading.lengths, padding)
    return {field: rows[field][: reading.ticks * reading.lanes] for field in pool}


def task_stream(
    stream: DataStream,
    tree: Branch,
    asked: Mapping[str, Layout],
    kinds: Mapping[str, tuple[Kind, ...]],
    seed: int,
) -> grain.IterDataset[dict[str, np.ndarray]]:
    depth = depth_of(tree)
    dtypes = {field: first_leaf(tree).arrays[field].dtype for field in asked}
    readings = {level: reading_of(asked, kinds, level) for level in range(depth + 1)}

    def blank(level: int, count: int) -> dict[str, np.ndarray]:
        return {
            field: np.full(
                (count, *(extent(axis) for axis in found.axes if axis.level <= level), *found.shape),
                stream.padding[field],
                dtypes[field],
            )
            for field, found in asked.items()
        }

    def picks_of(node: Branch, level: int, picking: Picking, seed: int, number: int) -> np.ndarray:
        lanes = readings[level].lanes
        match picking.who:
            case Shared():
                return pass_order(node.count, lanes, stream.shuffle, fold_in(seed, number))
            case Pinned():
                if node.count != lanes:
                    raise ValueError(f"{node.count} members pinned to {lanes} lanes; pinning needs one member per lane")
                return np.arange(node.count)

    def group_rows(
        node: Branch,
        level: int,
        picking: Picking,
        inner: Sequence[Picking],
        picks: Sequence[int],
        numbers: Iterable[int],
        seed: int,
    ) -> dict[str, np.ndarray]:
        members = [
            blank(level - 1, picking.stay)
            if pick < 0
            else blocks_of(
                node.member(int(pick)),
                level - 1,
                inner,
                picking.stay,
                fold_in(seed, zlib.crc32(b"member"), int(number), int(pick)),
            )
            for pick, number in zip(picks, numbers)
        ]
        return {field: np.concatenate(np.stack([member[field] for member in members], axis=1)) for field in asked}

    def blocks_of(node: TaskTree, level: int, pickings: Sequence[Picking], count: int, seed: int) -> dict[str, np.ndarray]:
        reading = readings[level]
        match node:
            case Leaf(arrays):
                pool = {field: arrays[field] for field in asked}
                longer = replace(reading, ticks=reading.ticks * count)
                rows = fresh_call(pool, longer, stream.shuffle, stream.padding, seed)
            case Branch():
                picking, *inner = pickings
                pick_seed = fold_in(seed, zlib.crc32(b"pick"))
                picked = (
                    (group, number)
                    for number in itertools.count()
                    for group in itertools.batched(picks_of(node, level, picking, pick_seed, number), reading.lanes)
                )
                groups = (
                    group_rows(node, level, picking, inner, group, itertools.repeat(number), seed)
                    for group, number in picked
                )
                taken_groups = list(itertools.islice(groups, math.ceil(count * reading.ticks / picking.stay)))
                wanted = count * reading.ticks * reading.lanes
                rows = {field: np.concatenate([group[field] for group in taken_groups])[:wanted] for field in asked}
        return {
            field: np.stack([shaped(reading, field, block) for block in np.split(rows[field], count)]) for field in asked
        }

    picking, *inner = stream.picking
    top = readings[depth]

    def numbered(number: int, node: Branch) -> dict[str, np.ndarray]:
        picks = picks_of(node, depth, picking, seed, number)
        return {"pick": picks, "pass": np.full(len(picks), number)}

    passes = grain.MapDataset.source([tree]).repeat().map_with_index(numbered)
    in_order = passes.to_iter_dataset(grain.ReadOptions(num_threads=0, prefetch_buffer_size=0))
    groups = grain.experimental.RebatchIterDataset(in_order, batch_size=top.lanes)
    rows = groups.map(lambda group: group_rows(tree, depth, picking, inner, group["pick"], group["pass"], seed))
    calls = grain.experimental.RebatchIterDataset(rows, batch_size=top.ticks * top.lanes)
    return calls.map(lambda call: {stream.prefix + field: shaped(top, field, call[field]) for field in asked})


def streams_of(
    layouts: Mapping[str, Layout],
    stream: DataStream,
    root: str,
    global_seed: int,
    loader_seed: int,
) -> list[grain.IterDataset[dict[str, np.ndarray]]]:
    match stream.seed:
        case FromRun():
            data_seed, order_seed = global_seed, loader_seed
        case Fixed(seed=fixed):
            data_seed, order_seed = fixed, fixed
    tree = tree_of(stream.pool, root, data_seed)
    arrays = first_leaf(tree).arrays
    seed = fold_in(data_seed, zlib.crc32(b"loader"), order_seed, zlib.crc32(stream.prefix.encode()))
    task_seed = fold_in(data_seed, zlib.crc32(b"tasks"), order_seed)
    if len(stream.picking) != depth_of(tree):
        raise ValueError(f"{stream.prefix} data has {depth_of(tree)} levels of tasks; picking has {len(stream.picking)}")
    asked = {field: layouts[stream.prefix + field] for field in arrays if stream.prefix + field in layouts}
    if wrong := {field: found.level for field, found in asked.items() if found.level != depth_of(tree)}:
        raise ValueError(
            f"{stream.prefix} data has {depth_of(tree)} levels of tasks; per_task marks around these inputs: {wrong}"
        )
    kinds = {field: kinds_of(found, arrays[field]) for field, found in asked.items()}
    ticks_and_lanes = {
        field: tuple(axis for axis, kind in zip(found.axes, kinds[field]) if kind != Time())
        for field, found in asked.items()
    }
    groups = [
        [field for field in asked if ticks_and_lanes[field] == same] for same in dict.fromkeys(ticks_and_lanes.values())
    ]
    match tree:
        case Leaf():
            return [
                example_stream(
                    stream,
                    {field: arrays[field] for field in fields},
                    reading_of({field: asked[field] for field in fields}, kinds, 0),
                    seed,
                )
                for fields in groups
            ]
        case Branch():
            return [
                task_stream(stream, tree, {field: asked[field] for field in fields}, kinds, task_seed)
                for fields in groups
            ]


def dataloader(
    layouts: Mapping[str, Layout],
    streams: tuple[DataStream, ...],
    root: str,
    global_seed: int,
    loader_seed: int,
) -> grain.IterDataset[Env]:
    per_call = [arrays for stream in streams for arrays in streams_of(layouts, stream, root, global_seed, loader_seed)]
    side_by_side = cast(
        grain.IterDataset[tuple[dict[str, np.ndarray], ...]],
        grain.experimental.ZipIterDataset(per_call),
    )
    return side_by_side.map(
        lambda parts: Env(data=pmap({name: DATA(jnp.asarray(array)) for part in parts for name, array in part.items()}))
    )
