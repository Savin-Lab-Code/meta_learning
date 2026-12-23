from collections.abc import Mapping
from dataclasses import replace
from functools import reduce
from typing import overload
from plum import dispatch
from pyrsistent import pmap

from ..environment.layout import Axis, Layout, Mapped, Scanned
from ..environment.record import swap_name
from ..environment.reset_schedule import Always, Flagged
from .term import (
    Batch,
    Borrow,
    Cell,
    Gradient,
    Learn,
    Lift,
    PerTask,
    Rename,
    Reparam,
    Reset,
    Scan,
    Source,
    Tensor,
    Term,
    Then,
)


def wrapped(inner: Mapping[str, Layout], names: frozenset[str], axis: Axis) -> Mapping[str, Layout]:
    def around(outermost: tuple[Axis, ...], *rest: tuple[Axis, ...]) -> tuple[tuple[Axis, ...], ...]:
        return ((axis, *outermost), *rest)

    return pmap(
        {
            name: replace(
                found,
                levels=around(*found.levels),
            )
            if name in names
            else found
            for name, found in inner.items()
        }
    )


@overload
def layout(t: Source) -> Mapping[str, Layout]:
    return pmap({t.name: Layout(t.shape, ((),))})


@overload
def layout[X, Y](t: Cell[X, Y] | Lift[X, Y]) -> Mapping[str, Layout]:
    return pmap()


@overload
def layout[X, Y, Z, U, V](t: Then[X, Y, Z] | Tensor[X, Y, U, V]) -> Mapping[str, Layout]:
    return pmap({**layout(t.g), **layout(t.f)})


@overload
def layout[X, Y](t: Rename[X, Y]) -> Mapping[str, Layout]:
    return pmap({reduce(swap_name, t.transpositions[::-1], name): found for name, found in layout(t.cell).items()})


@overload
def layout[X, Y](t: Reparam[X, Y] | Gradient[X, Y]) -> Mapping[str, Layout]:
    return layout(t.cell)


@overload
def layout[X, Y](t: Reset[X, Y]) -> Mapping[str, Layout]:
    match t.schedule:
        case Always():
            return layout(t.cell)
        case Flagged(name):
            return pmap({**layout(t.cell), name: Layout((), ((),))})


@overload
def layout[X, Y](t: Learn[X, Y] | Borrow[X, Y]) -> Mapping[str, Layout]:
    return layout(t.body)


@overload
def layout[X, Y](t: Scan[X, Y]) -> Mapping[str, Layout]:
    return wrapped(layout(t.cell), t.to_scan, Scanned(t.length))


@overload
def layout[X, Y](t: Batch[X, Y]) -> Mapping[str, Layout]:
    return wrapped(layout(t.cell), t.to_map, Mapped(t.size))


@overload
def layout[X, Y](t: PerTask[X, Y]) -> Mapping[str, Layout]:
    return pmap({name: replace(found, levels=((), *found.levels)) for name, found in layout(t.cell).items()})


@overload
def layout[X, Y](t: Term[X, Y]) -> Mapping[str, Layout]:
    raise NotImplementedError(type(t).__name__)


@dispatch
def layout[X, Y](t: Term[X, Y]) -> Mapping[str, Layout]:
    raise NotImplementedError
