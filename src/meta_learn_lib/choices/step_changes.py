from dataclasses import dataclass
from typing import Callable, overload
import jax.numpy as jnp
from jax.typing import ArrayLike
from plum import dispatch

from ..environment.env import St


@dataclass(frozen=True)
class StepChange: ...


@dataclass(frozen=True)
class Damped(StepChange):
    """Lets the influence fade: ``mu`` times the old influence is taken off at every step.

    Attributes:
        mu: Strength of the damping. ``0.0`` changes nothing.
    """

    mu: float


@dataclass(frozen=True)
class Mixed(StepChange):
    """Averages the influence over time: ``beta`` times the new one plus ``1 - beta`` times the old one.

    Attributes:
        beta: Share of the new influence. ``1.0`` changes nothing.
    """

    beta: float


@dataclass(frozen=True)
class HeldUntil(StepChange):
    step: int
    tick: str


@overload
def step_change(t: Damped) -> Callable[[St, ArrayLike, ArrayLike], tuple[ArrayLike, ArrayLike]]:
    return lambda state, scale, shift: (scale, shift - t.mu)


@overload
def step_change(t: Mixed) -> Callable[[St, ArrayLike, ArrayLike], tuple[ArrayLike, ArrayLike]]:
    return lambda state, scale, shift: (t.beta * scale, t.beta * shift + (1 - t.beta))


@overload
def step_change(t: HeldUntil) -> Callable[[St, ArrayLike, ArrayLike], tuple[ArrayLike, ArrayLike]]:
    def change(state: St, scale: ArrayLike, shift: ArrayLike) -> tuple[ArrayLike, ArrayLike]:
        started = state.scalars[t.tick] >= t.step
        return jnp.where(started, scale, 0.0), jnp.where(started, shift, 1.0)

    return change


@overload
def step_change(t: StepChange) -> Callable[[St, ArrayLike, ArrayLike], tuple[ArrayLike, ArrayLike]]:
    raise TypeError(f"no step change for {type(t).__name__}")


@dispatch
def step_change(t: StepChange) -> Callable[[St, ArrayLike, ArrayLike], tuple[ArrayLike, ArrayLike]]:
    raise TypeError(f"no step change for {type(t).__name__}")
