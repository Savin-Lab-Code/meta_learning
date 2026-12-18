from functools import reduce
from typing import Callable, Sequence
import equinox as eqx
import jax
from jax.typing import DTypeLike
from jaxtyping import PyTree
import optax
import pyrsistent
from donotation import do
from pyrsistent import PVector, pmap, pvector
from pyrsistent.typing import PMap

from ..category.lens import Lens, wiring
from ..category.lib_types import Monoid, Proxy
from ..category.mealy import Mealy
from ..category.paralens import ParaLens
from ..category.writer import censor, pure
from ..lib_types import PRNG
from ..utility.distributions import SAMPLER
from ..utility.util import add_cotangents
from .env import Env, Log, Par, St


def mapwise[V](f: Callable[[PMap[str, V]], PMap[str, V]]) -> Callable[[Env], Env]:
    return lambda e: jax.tree.map(f, e, is_leaf=lambda x: isinstance(x, pyrsistent.PMap))


def recordwise() -> Monoid[Env, Env]:
    def mappend(left: Env, right: Env) -> Env:
        return jax.tree.map(
            lambda l, r: l.update_with(add_cotangents, dict(sorted(r.items()))),
            left,
            right,
            is_leaf=lambda x: isinstance(x, pyrsistent.PMap),
        )

    return Monoid(mapwise(lambda _: pmap()), mappend)


def entries(e: Env) -> tuple[tuple[str, PyTree], ...]:
    maps = jax.tree.leaves(e, is_leaf=lambda x: isinstance(x, pyrsistent.PMap))
    return tuple((name, value) for found in maps for name, value in sorted(found.items()))


def names(e: Env) -> frozenset[str]:
    return frozenset(name for name, _ in entries(e))


def restrict_keys(names: frozenset[str]) -> Callable[[Env], Env]:
    return mapwise(lambda m: pmap({k: v for k, v in m.items() if k in names}))


def without_keys(names: frozenset[str]) -> Callable[[Env], Env]:
    return mapwise(lambda m: pmap({k: v for k, v in m.items() if k not in names}))


def over_keys[V](names: frozenset[str], f: Callable[[V], V]) -> Callable[[Env], Env]:
    def chosen(m: PMap[str, V]) -> PMap[str, V]:
        return pmap({k: f(v) if k in names else v for k, v in sorted(m.items())})

    return mapwise(chosen)


def keep_left(left: Env, right: Env) -> Env:
    return recordwise().mappend(left, without_keys(names(left))(right))


def add_noise(state: Env, sampler: SAMPLER, key: Callable[[str], PRNG]) -> Env:
    def sample(leaf_key: jax.Array, shape: Sequence[int], dtype: DTypeLike) -> jax.Array:
        return sampler(PRNG(leaf_key), tuple(shape))

    def random_like(values: PMap[str, PyTree]) -> PMap[str, PyTree]:
        return pmap(
            {
                name: optax.tree_utils.tree_random_like(key(name), value, sample)
                for name, value in sorted(values.items())
            }
        )

    float_state = eqx.filter(state, eqx.is_inexact_array)
    noise_state = mapwise(random_like)(float_state)
    return recordwise().mappend(state, noise_state)


def split(names: frozenset[str], monoid: Monoid[Env, Env]) -> Lens[Env, Env, Env, tuple[Env, Env], tuple[Env, Env]]:
    def backward(parts: tuple[Env, Env]) -> Env:
        chosen, rest = parts
        return monoid.mappend(chosen, rest)

    return wiring(Proxy[Env](), lambda e: (restrict_keys(names)(e), without_keys(names)(e)), backward)


def join(names: frozenset[str], monoid: Monoid[Env, Env]) -> Lens[Env, tuple[Env, Env], tuple[Env, Env], Env, Env]:
    def forward(parts: tuple[Env, Env]) -> Env:
        chosen, rest = parts
        return monoid.mappend(chosen, rest)

    return wiring(Proxy[Env](), forward, lambda e: (restrict_keys(names)(e), without_keys(names)(e)))


def swap_name(k: str, ab: tuple[str, str]) -> str:
    a, b = ab
    match (k == a, k == b):
        case (True, _):
            return b
        case (_, True):
            return a
        case _:
            return k


def relabel(order: tuple[tuple[str, str], ...]) -> Callable[[Env], Env]:
    def transpose[V](m: PMap[str, V], ab: tuple[str, str]) -> PMap[str, V]:
        return pmap({swap_name(k, ab): v for k, v in m.items()})

    return mapwise(lambda m: reduce(transpose, order, m))


def relabel_log[X, DX, Y, DY](
    lens: Lens[Log, X, DX, Y, DY],
    transpositions: tuple[tuple[str, str], ...],
) -> Lens[Log, X, DX, Y, DY]:
    relabel_entry = relabel(transpositions)

    def relabel_entries(log: PVector[Log]) -> PVector[Log]:
        return pvector(map(relabel_entry, log))

    @do()
    def run(x: X):
        y, backward = yield from censor(relabel_entries, lens.run(x))
        return pure(Proxy[Log](), (y, lambda dy: censor(relabel_entries, backward(dy))))

    return Lens(run)


def rename[X, DX, Y, DY](
    cell: Mealy[Log, Par, Par, St, St, X, DX, Y, DY],
    transpositions: tuple[tuple[str, str], ...],
) -> Mealy[Log, Par, Par, St, St, X, DX, Y, DY]:
    to_inner = wiring(Proxy[Env](), relabel(transpositions), relabel(transpositions[::-1]))
    to_outer = wiring(Proxy[Env](), relabel(transpositions[::-1]), relabel(transpositions))
    step = (
        cell.step.reparam(to_inner, cell.step.monoid)
        .pre(to_inner.first(Proxy[tuple[X, DX]]()))
        .post(to_outer.first(Proxy[tuple[Y, DY]]()))
    )
    return Mealy(ParaLens(relabel_log(step.arrow, transpositions[::-1]), step.monoid))


def fold(log: PVector[Env]) -> Env:
    def step(acc: Env, entry: Env) -> Env:
        clash = names(acc) & names(entry)
        if clash:
            raise ValueError(f"logged twice: {sorted(clash)}")
        return recordwise().mappend(acc, entry)

    return reduce(step, log, Env())
