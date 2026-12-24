from collections.abc import Callable, Mapping
from dataclasses import dataclass
import jax
import jax.numpy as jnp
from jaxtyping import PyTree
from pyrsistent import pmap

from ..category.lib_types import Proxy
from ..category.writer import Writer, pure
from ..environment.env import Env, Log, Par, St
from ..environment.origin import Origin
from ..environment.reset_schedule import Always
from ..environment.shared_gradient import SummedInside
from ..language.term import Cell, Term
from ..lib_types import ACTIVATION, PRNG, SCALAR
from ..library.wiring import average
from .rules import Backprop, GradientRule, noise_of, with_gradient_rule

PARAMS = "params"
BATCH = "batch"
MEMORY = "memory"
KEY = "key"
STARTS = "starts"
THROUGH_TIME = "through_time"
RESTARTED = frozenset({MEMORY, THROUGH_TIME, noise_of(THROUGH_TIME)})

type Hyperparameters = Mapping[str, jax.Array]
type ModelStep = Callable[[PyTree, Hyperparameters, PyTree, PyTree, PRNG], tuple[PyTree, jax.Array]]
type TrainingLoss = Callable[[PyTree, Hyperparameters, PyTree, PRNG], jax.Array]


@dataclass(frozen=True)
class OneStep: ...


@dataclass(frozen=True)
class Steps:
    count: int


@dataclass(frozen=True)
class Together: ...


@dataclass(frozen=True)
class EachAlone:
    count: int


@dataclass(frozen=True)
class StartsOver: ...


@dataclass(frozen=True)
class GoesOn: ...


@dataclass(frozen=True)
class Recurrent:
    step: ModelStep
    start: Callable[[PyTree], PyTree]
    time: OneStep | Steps
    examples: Together | EachAlone
    through_time: GradientRule
    memory: StartsOver | GoesOn


def from_loss(training_loss: TrainingLoss) -> Recurrent:
    def step(
        params: PyTree,
        hyperparameters: Hyperparameters,
        memory: PyTree,
        batch: PyTree,
        key: PRNG,
    ) -> tuple[PyTree, jax.Array]:
        return memory, training_loss(params, hyperparameters, batch, key)

    return Recurrent(
        step=step,
        start=lambda params: (),
        time=OneStep(),
        examples=Together(),
        through_time=Backprop(),
        memory=StartsOver(),
    )


def loss_of(
    model: Recurrent,
    params: PyTree,
    hyperparameters: Mapping[str, float],
) -> Term[tuple[()], jax.Array]:
    def step(p: Par, s: St, x: tuple[()]) -> Writer[Log, tuple[St, jax.Array]]:
        step_key, next_key = jax.random.split(s.prngs[KEY])
        next_memory, loss = model.step(
            p.arrays[PARAMS],
            {name: p.scalars[name] for name in hyperparameters},
            s.activations[MEMORY],
            p.data[BATCH],
            PRNG(step_key),
        )
        with_memory = Env.activations[MEMORY].set(s, ACTIVATION(next_memory))
        return pure(Proxy[Log](), (Env.prngs[KEY].set(with_memory, PRNG(next_key)), loss))

    def init(key: Callable[[str], PRNG]) -> Par:
        return Env(
            arrays=pmap({PARAMS: params}),
            scalars=pmap({name: SCALAR(jnp.asarray(value, float)) for name, value in hyperparameters.items()}),
        )

    def start(p: Par, key: Callable[[str], PRNG]) -> St:
        return Env(
            activations=pmap({MEMORY: ACTIVATION(model.start(p.arrays[PARAMS]))}),
            prngs=pmap({KEY: key(KEY)}),
        )

    one_step = with_gradient_rule(
        term=Cell(step, Origin(init, start)),
        rule=model.through_time,
        targets=frozenset({PARAMS}),
        states=frozenset({MEMORY}),
        memory=THROUGH_TIME,
    )
    match model.time:
        case OneStep():
            over_time = one_step
        case Steps(count):
            over_time = one_step.scan(to_scan=frozenset({BATCH}), length=count) >> average()
    match model.examples:
        case Together():
            over_examples = over_time
        case EachAlone(count):
            each = RESTARTED | {BATCH, KEY}
            over_examples = over_time.batch(to_map=each, size=count, shared_gradient=SummedInside()) >> average()
    match model.memory:
        case StartsOver():
            return over_examples.reset(to_reset=RESTARTED, prng=STARTS, schedule=Always())
        case GoesOn():
            return over_examples


def held_out_loss(
    validation_loss: Callable[[PyTree, PyTree], jax.Array],
    params: PyTree,
) -> Term[tuple[()], jax.Array]:
    def step(p: Par, s: St, x: tuple[()]) -> Writer[Log, tuple[St, jax.Array]]:
        return pure(Proxy[Log](), (s, validation_loss(p.arrays[PARAMS], p.data[BATCH])))

    def init(key: Callable[[str], PRNG]) -> Par:
        return Env(arrays=pmap({PARAMS: params}))

    return Cell(step, Origin(init, lambda p, key: Env()))
