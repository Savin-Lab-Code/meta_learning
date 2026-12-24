from dataclasses import dataclass
from typing import Callable, overload
import jax
import optax
from plum import dispatch


@dataclass(frozen=True)
class Momentum: ...


@dataclass(frozen=True)
class HeavyBall(Momentum):
    """Sums the gradients, each older one multiplied by ``momentum`` once more."""


@dataclass(frozen=True)
class AdamMoments(Momentum):
    """Averages the gradients and divides by the root of their averaged squares, as Adam does.

    Attributes:
        b2: Decay of the running mean of the squared gradient. A common choice is ``0.999``.
        eps: Added to the denominator, outside the square root. A common choice is ``1e-8``.
        eps_root: Added inside the square root.
    """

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
