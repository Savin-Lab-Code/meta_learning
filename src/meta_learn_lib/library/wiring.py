import jax
import jax.numpy as jnp

from ..backend import autodiff
from ..backend.autodiff import R, logged
from ..category import lens
from ..category.lib_types import Proxy, Unit
from ..choices.cuts import Cut, cut
from ..environment.env import Env
from ..language.term import Lift, Term


def identity[X]() -> Lift[X, X]:
    return Lift(lens.identity(Proxy[tuple[Env, X, X]]()))


def drop[X]() -> Lift[X, Unit]:
    return Lift(autodiff.drop(Proxy[X]()))


def copy[X]() -> Lift[X, tuple[X, X]]:
    return Lift(autodiff.copy(Proxy[tuple[X, X]]()))


def paired[X, Y, Z](main: Term[X, Y], other: Term[Unit, Z]) -> Term[X, tuple[Y, Z]]:
    return copy() >> (main @ (drop() >> other))


def fst[X, Z]() -> Lift[tuple[X, Z], X]:
    return Lift(autodiff.fst(Proxy[tuple[X, X, Z]]()))


def concat() -> Lift[tuple[jax.Array, jax.Array], jax.Array]:
    return Lift(R(lambda pair: jnp.concatenate([jnp.ravel(part) for part in pair])))


def add() -> Lift[tuple[jax.Array, jax.Array], jax.Array]:
    def plus(pair: tuple[jax.Array, jax.Array]) -> jax.Array:
        left, right = pair
        return left + right

    return Lift(R(plus))


def first() -> Lift[jax.Array, jax.Array]:
    return Lift(R(lambda outputs: outputs[0]))


def last() -> Lift[jax.Array, jax.Array]:
    return Lift(R(lambda outputs: outputs[-1]))


def total() -> Lift[jax.Array, jax.Array]:
    return Lift(R(jnp.sum))


def average() -> Lift[jax.Array, jax.Array]:
    return Lift(R(jnp.mean))


def interpolate(steps: int) -> Lift[tuple[jax.Array, jax.Array], jax.Array]:
    def between(ends: tuple[jax.Array, jax.Array]) -> jax.Array:
        start, end = ends
        return jax.vmap(lambda weight: (1 - weight) * start + weight * end)(jnp.linspace(0.0, 1.0, steps))

    return Lift(R(between))


def halves() -> Lift[jax.Array, tuple[jax.Array, jax.Array]]:
    def split(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        n = x.shape[0] // 2
        return x[:n], x[n:]

    return Lift(R(split))


def reshape(shape: tuple[int, ...]) -> Lift[jax.Array, jax.Array]:
    return Lift(R(lambda x: jnp.reshape(x, shape)))


def cut_image(kind: Cut) -> Lift[jax.Array, jax.Array]:
    return Lift(R(lambda image: cut(kind, image)))


def log(name: str) -> Lift[jax.Array, jax.Array]:
    return Lift(logged(Proxy[jax.Array](), name, lambda x: x))


def seed() -> Lift[jax.Array, Unit]:
    return Lift(autodiff.learning_rate())
