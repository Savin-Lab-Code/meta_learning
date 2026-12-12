import itertools
import math
import operator
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast
import grain
import jax.numpy as jnp
import numpy as np
from pyrsistent import pmap

from ..environment.env import Env
from ..environment.layout import Axis, Layout, Mapped, extent
from ..lib_types import DATA
from ..utility.util import fold_in
from .pools import Pool, number_of_examples, read
from .windows import in_windows, window_count, window_lengths


@dataclass(frozen=True)
class Feed:
    pool: Pool
    prefix: str
    shuffle: bool
    padding: Mapping[str, float]


def draw_axes(asked: Layout, examples: np.ndarray) -> tuple[Axis, ...]:
    walked = examples.ndim - 1 - len(asked.shape)
    return asked.axes[: len(asked.axes) - walked]


def examples_per_batch(axes: tuple[Axis, ...]) -> int:
    inside_out = tuple(reversed(axes))
    examples_inside = itertools.accumulate((extent(axis) for axis in inside_out), operator.mul)
    return next((examples for axis, examples in zip(inside_out, examples_inside) if isinstance(axis, Mapped)), 1)


def one_pass(
    pool: Mapping[str, np.ndarray],
    batch: int,
    shuffle: bool,
    padding: Mapping[str, float],
    seed: int,
) -> dict[str, np.ndarray]:
    count = number_of_examples(pool)
    order = np.random.default_rng(seed).permutation(count) if shuffle else np.arange(count)
    blanks = math.ceil(count / batch) * batch - count
    return {
        field: np.concatenate([examples[order], np.full((blanks, *examples.shape[1:]), padding[field], examples.dtype)])
        for field, examples in pool.items()
    }


def calls_with_axes(
    feed: Feed,
    arrays: Mapping[str, np.ndarray],
    asked: Mapping[str, Layout],
    axes: tuple[Axis, ...],
    seed: int,
) -> grain.IterDataset[dict[str, np.ndarray]]:
    pool = {field: arrays[field] for field in asked}
    batch = examples_per_batch(axes)
    examples_per_call = math.prod(extent(axis) for axis in axes)
    lengths = window_lengths(asked, axes, pool)
    windows = window_count(lengths, pool)
    whole_pool = grain.MapDataset.source([pool])
    forever = whole_pool.repeat()
    passes = forever.map_with_index(
        lambda number, whole: one_pass(whole, batch, feed.shuffle, feed.padding, fold_in(seed, number))
    )
    cut = passes.map(lambda whole_batches: in_windows(whole_batches, batch, windows, lengths, feed.padding))
    in_order = cut.to_iter_dataset(grain.ReadOptions(num_threads=0, prefetch_buffer_size=0))
    calls = grain.experimental.RebatchIterDataset(in_order, batch_size=examples_per_call)
    return calls.map(
        lambda call: {
            feed.prefix + field: call[field].reshape(tuple(extent(axis) for axis in found.axes) + found.shape)
            for field, found in asked.items()
        }
    )


def calls_of_feed(
    layouts: Mapping[str, Layout],
    feed: Feed,
    root: str,
    global_seed: int,
    loader_seed: int,
) -> list[grain.IterDataset[dict[str, np.ndarray]]]:
    arrays = read(feed.pool, root, global_seed)
    seed = fold_in(global_seed, zlib.crc32(b"loader"), loader_seed, zlib.crc32(feed.prefix.encode()))
    asked = {field: layouts[feed.prefix + field] for field in arrays if feed.prefix + field in layouts}
    axes = {field: draw_axes(found, arrays[field]) for field, found in asked.items()}
    groups = {
        drawn: {field: found for field, found in asked.items() if axes[field] == drawn} for drawn in set(axes.values())
    }
    return [calls_with_axes(feed, arrays, fields, drawn, seed) for drawn, fields in groups.items()]


def dataloader(
    layouts: Mapping[str, Layout],
    feeds: tuple[Feed, ...],
    root: str,
    global_seed: int,
    loader_seed: int,
) -> grain.IterDataset[Env]:
    streams = [stream for feed in feeds for stream in calls_of_feed(layouts, feed, root, global_seed, loader_seed)]
    side_by_side = cast(
        grain.IterDataset[tuple[dict[str, np.ndarray], ...]],
        grain.experimental.ZipIterDataset(streams),
    )
    return side_by_side.map(
        lambda parts: Env(data=pmap({name: DATA(jnp.asarray(array)) for part in parts for name, array in part.items()}))
    )
