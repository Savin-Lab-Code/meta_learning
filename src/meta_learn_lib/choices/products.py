from dataclasses import dataclass
from typing import Callable, overload
import jax
import jax.numpy as jnp
from plum import dispatch


@dataclass(frozen=True)
class ProbeStep: ...


@dataclass(frozen=True)
class Relative(ProbeStep):
    """Scales the finite difference step to the numbers involved.

    The step is ``epsilon * (1 + norm(state)) / norm(direction)``, so the same ``epsilon`` works for large and small
    states.
    """


@dataclass(frozen=True)
class Absolute(ProbeStep):
    """Uses ``epsilon`` as the finite difference step, as it is."""


@overload
def probe_step(t: Relative) -> Callable[[float, jax.Array, jax.Array], jax.Array | float]:
    return lambda epsilon, primal, tangent: (
        epsilon * (1.0 + jnp.linalg.norm(primal)) / jnp.maximum(jnp.linalg.norm(tangent), 1e-30)
    )


@overload
def probe_step(t: Absolute) -> Callable[[float, jax.Array, jax.Array], jax.Array | float]:
    return lambda epsilon, primal, tangent: epsilon


@overload
def probe_step(t: ProbeStep) -> Callable[[float, jax.Array, jax.Array], jax.Array | float]:
    raise TypeError(f"no probe step for {type(t).__name__}")


@dispatch
def probe_step(t: ProbeStep) -> Callable[[float, jax.Array, jax.Array], jax.Array | float]:
    raise TypeError(f"no probe step for {type(t).__name__}")


@dataclass(frozen=True)
class Exact: ...


@dataclass(frozen=True)
class FiniteDifference:
    epsilon: float
    step: ProbeStep


type Product = Exact | FiniteDifference
