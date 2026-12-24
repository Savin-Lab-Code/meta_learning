from dataclasses import dataclass
from typing import Callable, overload
import jax
import optax
from plum import dispatch


@dataclass(frozen=True)
class Momentum: ...


@dataclass(frozen=True)
class HeavyBall(Momentum): ...


@dataclass(frozen=True)
class AdamMoments(Momentum):
    b2: float
    eps: float
    eps_root: float


@overload
def momentum_step(t: HeavyBall) -> Callable[[jax.Array], optax.GradientTransformation]:
    return lambda decay: optax.trace(decay=decay, nesterov=False)


@overload
def momentum_step(t: AdamMoments) -> Callable[[jax.Array], optax.GradientTransformation]:
    return lambda b1: optax.scale_by_adam(b1=b1, b2=t.b2, eps=t.eps, eps_root=t.eps_root)


@overload
def momentum_step(t: Momentum) -> Callable[[jax.Array], optax.GradientTransformation]:
    raise TypeError(f"no momentum step for {type(t).__name__}")


@dispatch
def momentum_step(t: Momentum) -> Callable[[jax.Array], optax.GradientTransformation]:
    raise TypeError(f"no momentum step for {type(t).__name__}")
