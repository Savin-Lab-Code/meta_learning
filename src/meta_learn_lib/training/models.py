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
class OneStep:
    """The step sees a batch once. The batch has no time axis."""


@dataclass(frozen=True)
class Steps:
    """The step runs over a time axis, and the losses are averaged.

    Attributes:
        count: Length of the time axis of a batch.
    """

    count: int


@dataclass(frozen=True)
class Together:
    """The step gets all examples of a batch at once, as batch normalization needs."""


@dataclass(frozen=True)
class EachAlone:
    """The step is written for a single example and runs for every example by itself. The losses are averaged.

    With a forward rule through time this is much cheaper than ``Together``, because every example keeps its own small
    influence instead of sharing a big one.

    Attributes:
        count: Number of examples in a batch, its leading axis.
    """

    count: int


@dataclass(frozen=True)
class StartsOver:
    """The memory starts again from ``start(params)``, with the current parameters, at every batch."""


@dataclass(frozen=True)
class GoesOn:
    """The memory at the end of a batch is where the next batch starts, as for one long stream cut into windows."""


@dataclass(frozen=True)
class Recurrent:
    """A model with memory, given by one step of plain JAX.

    Use it when a loss needs something from the step before that is neither a parameter nor data: the hidden state of a
    recurrent network, or running statistics. For anything else, ``from_loss`` is simpler.

    The leading axes of a batch follow from ``examples`` and ``time``: ``(examples, time, ...)`` for
    ``EachAlone`` and ``Steps``, ``(time, ...)`` for ``Together`` and ``Steps``.

    Example:
        >>> import jax.numpy as jnp
        >>> from meta_learn_lib.training.models import EachAlone, GoesOn, Recurrent, Steps
        >>> from meta_learn_lib.training.rules import Rtrl
        >>> def step(params, hyperparameters, memory, now, key):
        ...     x, y = now
        ...     memory = jnp.tanh(params["w"] @ memory + params["u"] @ x)
        ...     return memory, jnp.mean((params["v"] @ memory - y) ** 2)
        >>> model = Recurrent(
        ...     step=step,
        ...     start=lambda params: params["h0"],
        ...     time=Steps(count=28),
        ...     examples=EachAlone(count=100),
        ...     through_time=Rtrl(),
        ...     memory=GoesOn(),
        ... )

    Attributes:
        step: ``step(params, hyperparameters, memory, now, key) -> (memory, loss)``. ``now`` is the batch at one time
            step, ``key`` is a new random key at every call, and ``loss`` is a scalar. The memory may be any pytree,
            but must keep its shape.
        start: ``start(params) -> memory``, the memory before the first step.
        time: ``Steps(count)`` to run over a time axis, ``OneStep()`` if there is none.
        examples: ``EachAlone(count)`` for a step written for one example, ``Together()`` for a whole batch.
        through_time: How the gradient of the parameters travels through the memory: ``Backprop()``, ``Rtrl()``,
            ``Uoro(...)``, or a changed or measured version of a forward rule.
        memory: ``StartsOver()`` at every batch, or ``GoesOn()`` into the next one.
    """

    step: ModelStep
    start: Callable[[PyTree], PyTree]
    time: OneStep | Steps
    examples: Together | EachAlone
    through_time: GradientRule
    memory: StartsOver | GoesOn


def from_loss(training_loss: TrainingLoss) -> Recurrent:
    """Turns a plain loss function into something that can be trained and tuned.

    Example:
        >>> import jax.numpy as jnp
        >>> from meta_learn_lib.training.models import from_loss
        >>> def training_loss(params, hyperparameters, batch, key):
        ...     x, y = batch
        ...     error = jnp.mean((x @ params["w"] - y) ** 2)
        ...     return error + hyperparameters["l2"] * jnp.sum(params["w"] ** 2)
        >>> model = from_loss(training_loss)

    Args:
        training_loss: ``training_loss(params, hyperparameters, batch, key) -> loss``, with a scalar loss.
            ``hyperparameters`` maps the names you declare to their current values. ``key`` is a new random key at
            every step, for dropout or sampling; ignore it if your loss is not random.

    Returns:
        The loss as a ``Recurrent`` without memory, for the ``training`` argument of ``train``,
        ``tune_while_training`` and ``learn_the_start``.
    """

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
