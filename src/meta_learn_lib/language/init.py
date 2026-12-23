from functools import reduce
from typing import Callable, overload
import equinox as eqx
import jax
import jax.numpy as jnp
from plum import dispatch
from pyrsistent import pmap

from ..environment.env import Env, Par, St
from ..environment.record import keep_left, relabel, restrict_keys, swap_name, without_keys
from ..environment.reset_schedule import Always, Flagged
from ..lib_types import PRNG
from ..utility.util import by_name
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


def outer_key[X, Y](t: Rename[X, Y], key: Callable[[str], PRNG]) -> Callable[[str], PRNG]:
    def outer(name: str) -> str:
        return reduce(swap_name, t.transpositions[::-1], name)

    return lambda name: key(outer(name))


@overload
def init[X, Y](t: Cell[X, Y], key: Callable[[str], PRNG]) -> Env:
    return t.origin.init(key)


@overload
def init[X, Y](t: Lift[X, Y] | Source, key: Callable[[str], PRNG]) -> Env:
    return Env()


@overload
def init[X, Y, Z, U, V](t: Then[X, Y, Z] | Tensor[X, Y, U, V], key: Callable[[str], PRNG]) -> Env:
    return keep_left(init(t.f, key), init(t.g, key))


@overload
def init[X, Y](t: Rename[X, Y], key: Callable[[str], PRNG]) -> Env:
    return relabel(t.transpositions[::-1])(init(t.cell, outer_key(t, key)))


@overload
def init[X, Y](t: Reparam[X, Y], key: Callable[[str], PRNG]) -> Env:
    return t.reparametrization.seed(init(t.cell, key))


@overload
def init[X, Y](t: Batch[X, Y], key: Callable[[str], PRNG]) -> Env:
    only_mapped = restrict_keys(t.to_map)
    without_mapped = without_keys(t.to_map)

    def member(i: jax.Array) -> Par:
        def member_key(name: str) -> PRNG:
            return PRNG(jax.random.fold_in(key(name), i))

        member_params = init(t.cell, member_key)
        return only_mapped(member_params)

    mapped_params = eqx.filter_jit(eqx.filter_vmap(member))(jnp.arange(t.size))
    unbatched_params = init(t.cell, key)
    shared_params = without_mapped(unbatched_params)
    return keep_left(mapped_params, shared_params)


@overload
def init[X, Y](t: Learn[X, Y], key: Callable[[str], PRNG]) -> Env:
    targets_origin = t.opt.targets_origin(lambda body_key: init(t.body, body_key))
    body_params = init(t.body, key)
    untrained_params = without_keys(t.opt.targets)(body_params)
    saved_weights = targets_origin.init(key)
    kept_params = keep_left(untrained_params, saved_weights)
    hyperparameters = t.opt.origin.init(key)
    return keep_left(kept_params, hyperparameters)


@overload
def init[X, Y](t: Borrow[X, Y], key: Callable[[str], PRNG]) -> Env:
    borrowed_origin = t.borrowed.origin(lambda body_key: init(t.body, body_key))
    body_params = init(t.body, key)
    kept_params = without_keys(t.borrowed.names)(body_params)
    stored_start = borrowed_origin.init(key)
    return keep_left(kept_params, stored_start)


@overload
def init[X, Y](t: Reset[X, Y] | Scan[X, Y] | PerTask[X, Y], key: Callable[[str], PRNG]) -> Env:
    return init(t.cell, key)


@overload
def init[X, Y](t: Gradient[X, Y], key: Callable[[str], PRNG]) -> Env:
    gradient_memory_origin = t.learning_rule.gradient_memory_origin(lambda p, cell_key: start(t.cell, p, cell_key))
    cell_params = init(t.cell, key)
    gradient_memory_params = gradient_memory_origin.init(key)
    return keep_left(cell_params, gradient_memory_params)


@overload
def init[X, Y](t: Term[X, Y], key: Callable[[str], PRNG]) -> Env:
    raise NotImplementedError(type(t).__name__)


@dispatch
def init[X, Y](t: Term[X, Y], key: Callable[[str], PRNG]) -> Env:
    raise NotImplementedError


@overload
def start[X, Y](t: Cell[X, Y], p: Env, key: Callable[[str], PRNG]) -> Env:
    return t.origin.start(p, key)


@overload
def start[X, Y](t: Lift[X, Y] | Source, p: Env, key: Callable[[str], PRNG]) -> Env:
    return Env()


@overload
def start[X, Y, Z, U, V](t: Then[X, Y, Z] | Tensor[X, Y, U, V], p: Env, key: Callable[[str], PRNG]) -> Env:
    return keep_left(start(t.f, p, key), start(t.g, p, key))


@overload
def start[X, Y](t: Rename[X, Y], p: Env, key: Callable[[str], PRNG]) -> Env:
    inner_params = relabel(t.transpositions)(p)
    inner_state = start(t.cell, inner_params, outer_key(t, key))
    return relabel(t.transpositions[::-1])(inner_state)


@overload
def start[X, Y](t: Reparam[X, Y], p: Env, key: Callable[[str], PRNG]) -> Env:
    return start(t.cell, t.reparametrization.lens.get(p).value, key)


@overload
def start[X, Y](t: Reset[X, Y], p: Env, key: Callable[[str], PRNG]) -> Env:
    inside_state = start(t.cell, p, key)
    reset_key = Env(prngs=pmap({t.prng: key(t.prng)}))
    match t.schedule:
        case Always():
            outside_state = without_keys(t.to_reset)(inside_state)
            return keep_left(outside_state, reset_key)
        case Flagged():
            return keep_left(inside_state, reset_key)


@overload
def start[X, Y](t: Scan[X, Y], p: Env, key: Callable[[str], PRNG]) -> Env:
    scanned_params = restrict_keys(t.to_scan)(p)
    first_step_params = jax.tree.map(lambda a: a[0] if eqx.is_array(a) else a, scanned_params)
    first_params = keep_left(first_step_params, p)
    return start(t.cell, first_params, key)


@overload
def start[X, Y](t: Batch[X, Y], p: Env, key: Callable[[str], PRNG]) -> Env:
    only_mapped = restrict_keys(t.to_map)
    without_mapped = without_keys(t.to_map)
    shared_params = without_mapped(p)
    mapped_params = only_mapped(p)

    def member(i: jax.Array, member_params: Par, shared: Par) -> St:
        def member_key(name: str) -> PRNG:
            return PRNG(jax.random.fold_in(key(name), i))

        whole_params = keep_left(member_params, shared)
        member_state = start(t.cell, whole_params, member_key)
        return only_mapped(member_state)

    every_member = eqx.filter_jit(eqx.filter_vmap(member, in_axes=(0, 0, None)))
    mapped_state = every_member(jnp.arange(t.size), mapped_params, shared_params)
    first_member_params = jax.tree.map(lambda a: a[0] if eqx.is_array(a) else a, mapped_params)
    first_whole_params = keep_left(first_member_params, shared_params)
    first_state = start(t.cell, first_whole_params, key)
    shared_state = without_mapped(first_state)
    return keep_left(mapped_state, shared_state)


@overload
def start[X, Y](t: Learn[X, Y], p: Env, key: Callable[[str], PRNG]) -> Env:
    targets_origin = t.opt.targets_origin(lambda body_key: init(t.body, body_key))
    kept_params = without_keys(t.opt.state)(p)
    weights = targets_origin.start(p, key)
    memory_params = keep_left(weights, kept_params)
    memory = t.opt.origin.start(memory_params, key)
    learner_state = keep_left(weights, memory)
    body_params = t.opt.reparam.arrow.get((kept_params, learner_state)).value
    whole_params = keep_left(body_params, kept_params)
    body_state = start(t.body, whole_params, key)
    return keep_left(learner_state, body_state)


@overload
def start[X, Y](t: Borrow[X, Y], p: Env, key: Callable[[str], PRNG]) -> Env:
    borrowed_origin = t.borrowed.origin(lambda body_key: init(t.body, body_key))
    borrowed_state = borrowed_origin.start(p, key)
    body_params = keep_left(borrowed_state, p)
    body_state = start(t.body, body_params, key)
    return keep_left(borrowed_state, body_state)


@overload
def start[X, Y](t: Gradient[X, Y], p: Env, key: Callable[[str], PRNG]) -> Env:
    gradient_memory_origin = t.learning_rule.gradient_memory_origin(lambda q, cell_key: start(t.cell, q, cell_key))
    cell_state = start(t.cell, p, key)
    gradient_memory = gradient_memory_origin.start(p, key)
    return keep_left(cell_state, gradient_memory)


@overload
def start[X, Y](t: PerTask[X, Y], p: Env, key: Callable[[str], PRNG]) -> Env:
    return start(t.cell, p, key)


@overload
def start[X, Y](t: Term[X, Y], p: Env, key: Callable[[str], PRNG]) -> Env:
    raise NotImplementedError(type(t).__name__)


@dispatch
def start[X, Y](t: Term[X, Y], p: Env, key: Callable[[str], PRNG]) -> Env:
    raise NotImplementedError


def init_and_start[X, Y](t: Term[X, Y], key: PRNG) -> tuple[Par, St]:
    init_key, start_key = jax.random.split(key)
    p = init(t, by_name(PRNG(init_key)))
    return p, start(t, p, by_name(PRNG(start_key)))


def number_of_entries[X, Y](t: Term[X, Y], names: frozenset[str]) -> int:
    params = init(t, by_name(PRNG(jax.random.key(0))))
    arrays = eqx.filter(restrict_keys(names)(params), eqx.is_inexact_array)
    return sum(a.size for a in jax.tree.leaves(arrays))
