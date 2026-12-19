# The data loader.
#
# The program says, for each input name, which array it wants per call.
# This file builds those arrays from the data on disk, call after call, forever.
#
# Words used here:
#   example  one item of the pool: one picture, one sequence, one stream
#   call     one call of the compiled program; it runs many training steps at once
#   asked    what the program wants for one input: its axes, outermost first, and the shape of one piece
#   axis     one level of repetition in what the program asked for: a scan or a batch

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
from ..environment.layout import Axis, Layout, Mapped, Scanned, extent
from ..lib_types import DATA
from ..utility.util import fold_in
from .pools import Pool, number_of_examples, read
from .windows import in_windows, window_count


@dataclass(frozen=True)
class DataStream:
    """One stream of data for the program: where it comes from and how it is handed out.
      pool     where the examples come from
      prefix   put in front of every input name, like "train_"
      shuffle  a new order of examples on every pass over the pool
      padding  the value that fills up the last batch, per input name
    """
    pool: Pool
    prefix: str
    shuffle: bool
    padding: Mapping[str, float]


def walks_inside_one_example(asked: Layout, examples: np.ndarray) -> tuple[bool, ...]:
    """For each axis the program asked for: does it step through time inside one example?
    MNIST read row by row, asked as (500 steps, batch of 100, 28 rows): (no, no, yes).
    A whole picture read in one go has no time inside it, so every axis says no.
    """
    # how many axes of time one example has: 1 for the rows of a picture, 0 for a whole picture
    steps_to_walk = examples.ndim - 1 - len(asked.shape)
    inside_out = tuple(reversed(asked.axes))
    # going from the innermost axis outward: how many scans have been met so far
    scans_so_far = itertools.accumulate(isinstance(axis, Scanned) for axis in inside_out)
    # the innermost scans are the ones inside the example; a batch never is
    walks = tuple(isinstance(axis, Scanned) and seen <= steps_to_walk for axis, seen in zip(inside_out, scans_so_far))
    if (scanned := sum(walks)) < steps_to_walk:
        raise ValueError(f"an example has {steps_to_walk} axes of steps and the program scans {scanned} of them")
    return tuple(reversed(walks))


def drawing[T](items: tuple[T, ...], walks: tuple[bool, ...]) -> tuple[T, ...]:
    """Keep the items whose axis fetches other examples."""
    return tuple(itertools.compress(items, map(operator.not_, walks)))


def walking[T](items: tuple[T, ...], walks: tuple[bool, ...]) -> tuple[T, ...]:
    """Keep the items whose axis steps through time inside one example."""
    return tuple(itertools.compress(items, walks))


def examples_per_batch(axes: tuple[Axis, ...]) -> int:
    """How many examples go into one batch: the size of the innermost batch axis,
    times any scans that sit inside it. 1 when the program has no batch.
    """
    inside_out = tuple(reversed(axes))
    examples_inside = itertools.accumulate((extent(axis) for axis in inside_out), operator.mul)
    return next((examples for axis, examples in zip(inside_out, examples_inside) if isinstance(axis, Mapped)), 1)


def one_epoch(
    pool: Mapping[str, np.ndarray],
    batch: int,
    shuffle: bool,
    padding: Mapping[str, float],
    seed: int,
) -> dict[str, np.ndarray]:
    """One pass over the whole pool: the examples in a new order (or as they are),
    with blank examples added at the end so that the last batch is full.
    """
    count = number_of_examples(pool)
    order = np.random.default_rng(seed).permutation(count) if shuffle else np.arange(count)
    blanks = math.ceil(count / batch) * batch - count
    return {
        field: np.concatenate([examples[order], np.full((blanks, *examples.shape[1:]), padding[field], examples.dtype)])
        for field, examples in pool.items()
    }


def stream_of_arrays(
    stream: DataStream,
    arrays: Mapping[str, np.ndarray],
    asked: Mapping[str, Layout],
    walks: Mapping[str, tuple[bool, ...]],
    axes: tuple[Axis, ...],
    seed: int,
) -> grain.IterDataset[dict[str, np.ndarray]]:
    """The endless stream of arrays, one dict per call, for inputs that are fetched the same way."""
    pool = {field: arrays[field] for field in asked}
    batch = examples_per_batch(axes)
    examples_per_call = math.prod(extent(axis) for axis in axes)
    # for each input with time inside its examples: how many time steps the program reads in one go
    lengths = {
        field: extent(steps[0])
        for field, found in asked.items()
        if (
            steps := walking(
                found.axes,
                walks[field],
            )
        )
    }
    # how many such windows one example gives
    windows = window_count(lengths, pool)
    # go over the pool again and again
    whole_pool = grain.MapDataset.source([pool])
    forever = whole_pool.repeat()
    # each pass: shuffle and pad
    passes = forever.map_with_index(
        lambda number, whole: one_epoch(whole, batch, stream.shuffle, stream.padding, fold_in(seed, number))
    )
    # cut long examples into windows; rows come out as window 0 of each batch member, then window 1, and so on
    cut = passes.map(lambda whole_batches: in_windows(whole_batches, batch, windows, lengths, stream.padding))
    in_order = cut.to_iter_dataset(grain.ReadOptions(num_threads=0, prefetch_buffer_size=0))
    # take as many rows as one call needs
    calls = grain.experimental.RebatchIterDataset(in_order, batch_size=examples_per_call)

    def as_asked(field: str, rows: np.ndarray) -> np.ndarray:
        """Shape the rows of one call the way the program asked."""
        found = asked[field]
        asked_places = tuple(range(len(found.axes)))
        # the rows are built with the example-fetching axes first and the time axes last
        examples_then_steps = drawing(found.axes, walks[field]) + walking(found.axes, walks[field])
        # where each of those axes sits in what the program asked for
        their_asked_places = drawing(asked_places, walks[field]) + walking(asked_places, walks[field])
        built = rows.reshape(tuple(extent(axis) for axis in examples_then_steps) + found.shape)
        # move every axis to its place; nothing moves when time was already last
        return np.moveaxis(built, asked_places, their_asked_places)

    return calls.map(lambda call: {stream.prefix + field: as_asked(field, call[field]) for field in asked})


def streams_of(
    layouts: Mapping[str, Layout],
    stream: DataStream,
    root: str,
    global_seed: int,
    loader_seed: int,
) -> list[grain.IterDataset[dict[str, np.ndarray]]]:
    """All arrays of one data stream, call after call. Inputs that are fetched the same way are built together."""
    # read the pool from disk
    arrays = read(stream.pool, root, global_seed)
    # this data stream's own random seed
    seed = fold_in(global_seed, zlib.crc32(b"loader"), loader_seed, zlib.crc32(stream.prefix.encode()))
    # what the program asked for, for each input of this data stream that it uses
    asked = {field: layouts[stream.prefix + field] for field in arrays if stream.prefix + field in layouts}
    # for each input: which axes step through time inside one example
    walks = {field: walks_inside_one_example(found, arrays[field]) for field, found in asked.items()}
    # for each input: the axes that fetch other examples
    axes = {field: drawing(found.axes, walks[field]) for field, found in asked.items()}
    # inputs with the same fetching axes go together
    groups = {
        drawn: {field: found for field, found in asked.items() if axes[field] == drawn} for drawn in set(axes.values())
    }
    return [
        stream_of_arrays(stream, arrays, fields, {field: walks[field] for field in fields}, drawn, seed)
        for drawn, fields in groups.items()
    ]


def dataloader(
    layouts: Mapping[str, Layout],
    streams: tuple[DataStream, ...],
    root: str,
    global_seed: int,
    loader_seed: int,
) -> grain.IterDataset[Env]:
    """Every data stream side by side: one Env of data per call of the program."""
    per_call = [arrays for stream in streams for arrays in streams_of(layouts, stream, root, global_seed, loader_seed)]
    side_by_side = cast(
        grain.IterDataset[tuple[dict[str, np.ndarray], ...]],
        grain.experimental.ZipIterDataset(per_call),
    )
    return side_by_side.map(
        lambda parts: Env(data=pmap({name: DATA(jnp.asarray(array)) for part in parts for name, array in part.items()}))
    )
