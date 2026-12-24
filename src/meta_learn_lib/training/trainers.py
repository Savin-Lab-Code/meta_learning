from collections.abc import Callable, Mapping, Set
from dataclasses import dataclass
from functools import reduce
import equinox as eqx
import jax
from jaxtyping import PyTree
from pyrsistent import pmap

from ..choices.starters import Fresh, Stored
from ..environment.env import Env
from ..environment.optimizer import Optimizer
from ..environment.record import fold, keep_left, recordwise
from ..environment.reset_schedule import Always
from ..environment.shared_gradient import SummedInside
from ..language.build import build
from ..language.init import init_and_start
from ..language.term import Term
from ..lib_types import DATA, PRNG
from ..library.optimizers import first_order, projected
from ..library.validation import validation
from ..library.wiring import average, drop, log, seed
from ..utility.util import prefixed
from .learners import LEARNER_NUMBERS, Learner, optimizer_of
from .models import (
    BATCH,
    KEY,
    MEMORY,
    PARAMS,
    RESTARTED,
    STARTS,
    THROUGH_TIME,
    GoesOn,
    Recurrent,
    StartsOver,
    held_out_loss,
    loss_of,
)
from .rules import Backprop, ForwardRule, GradientRule, noise_of, with_gradient_rule

OUTER_PREFIX = "outer_"
TRAINING_BATCH = "training_batch"
VALIDATION_BATCH = "validation_batch"
THROUGH_TRAINING = "through_training"

type ValidationLoss = Callable[[PyTree, PyTree], jax.Array]
type Logs = dict[str, jax.Array]
type ProgramOf = Callable[[PyTree], Term[tuple[()], tuple[()]]]


@dataclass(frozen=True)
class Range:
    """The interval a learned number is kept in. It is clipped back after every outer step.

    Attributes:
        low: Smallest value allowed, ``-jnp.inf`` for no limit.
        high: Largest value allowed, ``jnp.inf`` for no limit.
    """

    low: float
    high: float


@dataclass(frozen=True)
class SecondOrder:
    """Differentiates through the inner gradients as well, as in the original MAML."""


@dataclass(frozen=True)
class FirstOrder:
    """Treats the inner gradients as constants. Cheaper than ``SecondOrder``, and an approximation."""


class TrainingState(eqx.Module):
    """Everything a trainer carries from one step to the next.

    It is a pytree, so ``equinox.tree_serialise_leaves`` can save it and ``jax.vmap`` can batch it. Read ``params`` and
    ``hyperparameters``; the other fields belong to the library.
    """

    parameters: Env
    state: Env

    @property
    def params(self) -> PyTree:
        """The current parameters, with the structure given to ``init``."""
        return self.state.arrays[PARAMS]

    @property
    def hyperparameters(self) -> dict[str, jax.Array]:
        """The current value of every hyperparameter by name, learned or not, with those of the inner learner."""
        numbers = keep_left(self.state, self.parameters).scalars
        return {name: value for name, value in numbers.items() if not name.startswith(OUTER_PREFIX)}


@dataclass(frozen=True)
class Trainer:
    """What ``train`` returns. You own the loop: call ``init`` once and ``step`` for every batch.

    Attributes:
        init: ``init(params, key) -> state``.
        step: ``step(state, batch) -> (state, logs)``. It is compiled at the first call. ``logs`` holds the
            ``"training_loss"`` before the update.
    """

    init: Callable[[PyTree, jax.Array], TrainingState]
    step: Callable[[TrainingState, PyTree], tuple[TrainingState, Logs]]


@dataclass(frozen=True)
class MetaTrainer:
    """What ``tune_while_training`` and ``learn_the_start`` return. You own the loop.

    Attributes:
        init: ``init(params, key) -> state``.
        step: ``step(state, training_batch, validation_batch) -> (state, logs)``. It is compiled at the first call.
            ``logs`` holds the ``"training_loss"`` before and the ``"validation_loss"`` after the inner update.
    """

    init: Callable[[PyTree, jax.Array], TrainingState]
    step: Callable[[TrainingState, PyTree, PyTree], tuple[TrainingState, Logs]]


def started_with(program_of: ProgramOf) -> Callable[[PyTree, jax.Array], TrainingState]:
    def init(params: PyTree, key: jax.Array) -> TrainingState:
        parameters, state = init_and_start(program_of(params), PRNG(key))
        return TrainingState(parameters=parameters, state=state)

    return init


def advanced_by(program_of: ProgramOf) -> Callable[[TrainingState, Mapping[str, PyTree]], tuple[TrainingState, Logs]]:
    @eqx.filter_jit
    def advance(before: TrainingState, batches: Mapping[str, PyTree]) -> tuple[TrainingState, Logs]:
        machine = build(program_of(before.params))
        data = Env(data=pmap({name: DATA(batch) for name, batch in batches.items()}))
        result = machine.step.arrow.run((recordwise().mappend(before.parameters, data), (before.state, ())))
        (state, _), _ = result.value
        return TrainingState(parameters=before.parameters, state=state), dict(fold(result.log).arrays)

    return advance


def checked_names(hyperparameters: Mapping[str, float], learned: Mapping[str, Range]) -> frozenset[str]:
    taken = {name for name in hyperparameters if name in LEARNER_NUMBERS or name.startswith(OUTER_PREFIX)}
    if taken:
        raise ValueError(f"the optimizers already use these names, pick others for your loss: {sorted(taken)}")
    known = LEARNER_NUMBERS | frozenset(hyperparameters)
    unknown = frozenset(learned) - known
    if unknown:
        raise ValueError(f"nothing is called {sorted(unknown)}; what can be learned: {sorted(known)}")
    return frozenset(learned)


def kept_in_range(optimizer: Optimizer, learned: Mapping[str, Range]) -> Optimizer:
    def keep(so_far: Optimizer, name: str) -> Optimizer:
        return projected(opt=so_far, names=frozenset({name}), low=learned[name].low, high=learned[name].high)

    return reduce(keep, sorted(learned), optimizer)


def states_of(model: Recurrent, inner: Optimizer) -> frozenset[str]:
    match model.memory, model.through_time:
        case StartsOver(), _:
            return inner.state
        case GoesOn(), Backprop():
            return inner.state | {MEMORY}
        case GoesOn(), _:
            return inner.state | {MEMORY, THROUGH_TIME}


def validated(validation_loss: ValidationLoss, params: PyTree) -> Term[tuple[()], jax.Array]:
    return validation(
        body=held_out_loss(validation_loss, params) >> log("loss"),
        trained=(frozenset({PARAMS}), Fresh()),
        to_reset=frozenset(),
        prng="resets",
    ).rename(prefixed(names=frozenset({BATCH, "loss", "resets"}), prefix="validation_"))


def train(training: Recurrent, inner: Learner) -> Trainer:
    """Trains parameters by gradient descent, with nothing learned on the side.

    For a plain loss this does what Optax does. It is here for models with memory, where ``through_time`` chooses how
    the gradient travels through time, and as the baseline to compare ``tune_while_training`` with.

    Example:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from meta_learn_lib.training.learners import Sgd
        >>> from meta_learn_lib.training.models import from_loss
        >>> from meta_learn_lib.training.trainers import train
        >>> def training_loss(params, hyperparameters, batch, key):
        ...     return jnp.mean((params["w"] - batch) ** 2)
        >>> trainer = train(
        ...     training=from_loss(training_loss),
        ...     inner=Sgd(learning_rate=0.1, weight_decay=0.0, momentum=0.0),
        ... )
        >>> state = trainer.init({"w": jnp.asarray(1.0)}, jax.random.key(0))
        >>> for batch in [jnp.zeros(8), jnp.zeros(8)]:
        ...     state, logs = trainer.step(state, batch)
        >>> print(f"{state.params['w']:.2f}")
        0.64

    Args:
        training: What to train: ``from_loss(...)`` or a ``Recurrent``. It gets no hyperparameters.
        inner: The optimizer of the parameters.

    Returns:
        A ``Trainer`` with ``init`` and ``step``.
    """

    def program_of(params: PyTree) -> Term[tuple[()], tuple[()]]:
        optimizer = optimizer_of(learner=inner, trained=(frozenset({PARAMS}), Fresh()), prefix="")
        return (loss_of(training, params, {}) >> log("training_loss") >> seed()).learn(optimizer)

    advance = advanced_by(program_of)
    return Trainer(
        init=started_with(program_of),
        step=lambda state, batch: advance(state, {BATCH: batch}),
    )


def tune_while_training(
    training: Recurrent,
    validation_loss: ValidationLoss,
    hyperparameters: Mapping[str, float],
    learned: Mapping[str, Range],
    inner: Learner,
    through_training: ForwardRule,
    tracked: Set[str],
    outer: Learner,
) -> MetaTrainer:
    """Learns hyperparameters while the parameters train, in a single run.

    Every step trains the parameters on one batch, measures the validation loss at the new parameters, and moves the
    learned hyperparameters down the gradient of that loss. The gradient reaches through all training steps so far, not
    just the last one, and training never has to start again.

    Example:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from meta_learn_lib.training.learners import Sgd
        >>> from meta_learn_lib.training.models import from_loss
        >>> from meta_learn_lib.training.rules import Rtrl
        >>> from meta_learn_lib.training.trainers import Range, tune_while_training
        >>> def loss(params, batch):
        ...     x, y = batch
        ...     return jnp.mean((x @ params["w"] - y) ** 2)
        >>> def training_loss(params, hyperparameters, batch, key):
        ...     return loss(params, batch) + hyperparameters["l2"] * jnp.sum(params["w"] ** 2)
        >>> tuner = tune_while_training(
        ...     training=from_loss(training_loss),
        ...     validation_loss=loss,
        ...     hyperparameters={"l2": 0.01},
        ...     learned={"learning_rate": Range(low=0.0, high=1.0), "l2": Range(low=0.0, high=jnp.inf)},
        ...     inner=Sgd(learning_rate=0.1, weight_decay=0.0, momentum=0.9),
        ...     through_training=Rtrl(),
        ...     tracked={"params", "optimizer"},
        ...     outer=Sgd(learning_rate=0.01, weight_decay=0.0, momentum=0.0),
        ... )
        >>> state = tuner.init({"w": jnp.ones(3)}, jax.random.key(0))
        >>> x = jax.random.normal(jax.random.key(1), (8, 3))
        >>> for _ in range(3):
        ...     state, logs = tuner.step(state, (x, x[:, 0]), (x, x[:, 0]))
        >>> sorted(logs)
        ['training_loss', 'validation_loss']
        >>> bool(state.hyperparameters["learning_rate"] != 0.1)
        True

    Args:
        training: What to train: ``from_loss(...)`` or a ``Recurrent``.
        validation_loss: ``validation_loss(params, batch) -> loss``. It gets no hyperparameters, because a
            regularizer that could lower the validation loss directly would simply be learned away.
        hyperparameters: Name and first value of every number your training loss reads. The names of the learner's own
            numbers, ``"learning_rate"``, ``"weight_decay"`` and ``"momentum"``, are taken.
        learned: Which numbers to learn, and the range each one stays in. Any name in ``hyperparameters``, or one of the
            learner's own three. The rest keep their first value.
        inner: The optimizer of the parameters.
        through_training: How the gradient travels through the training steps: ``Rtrl()``, ``Uoro(...)``, or a
            ``Changed`` or ``Measured`` version of them.
        tracked: What the gradient travels through. ``"params"`` is required. Add ``"optimizer"`` when the inner learner
            has momentum or is Adam, or the hypergradient is only approximate; leave it out for plain SGD to halve
            the influence. A model whose memory goes on can also track ``"memory"`` and, with a forward rule through
            time, ``"through_time"``.
        outer: The optimizer of the learned hyperparameters.

    Returns:
        A ``MetaTrainer`` with ``init`` and ``step``.

    Raises:
        ValueError: If ``learned``, ``hyperparameters`` or ``tracked`` holds a name that cannot be used. The message
            lists the names that can.
    """
    targets = checked_names(hyperparameters, learned)
    inner_optimizer = optimizer_of(learner=inner, trained=(frozenset({PARAMS}), Fresh()), prefix="")
    can_be_tracked = states_of(training, inner_optimizer)
    if not tracked <= can_be_tracked:
        raise ValueError(f"cannot track {sorted(tracked - can_be_tracked)}; can be tracked: {sorted(can_be_tracked)}")
    if PARAMS not in tracked:
        raise ValueError(f"{PARAMS} must be tracked, the validation loss sees nothing else")

    def program_of(params: PyTree) -> Term[tuple[()], tuple[()]]:
        outer_optimizer = optimizer_of(learner=outer, trained=(targets, Fresh()), prefix=OUTER_PREFIX)
        training_step = (loss_of(training, params, hyperparameters) >> log("training_loss") >> seed()).learn(
            inner_optimizer
        )
        followed = with_gradient_rule(
            term=training_step,
            rule=through_training,
            targets=targets,
            states=frozenset(tracked),
            memory=THROUGH_TRAINING,
        ).rename(((BATCH, TRAINING_BATCH),))
        return (followed >> validated(validation_loss, params) >> seed()).learn(kept_in_range(outer_optimizer, learned))

    advance = advanced_by(program_of)
    return MetaTrainer(
        init=started_with(program_of),
        step=lambda state, training_batch, validation_batch: advance(
            state,
            {TRAINING_BATCH: training_batch, VALIDATION_BATCH: validation_batch},
        ),
    )


def learn_the_start(
    training: Recurrent,
    validation_loss: ValidationLoss,
    hyperparameters: Mapping[str, float],
    learned: Mapping[str, Range],
    inner: Learner,
    inner_steps: int,
    order: FirstOrder | SecondOrder,
    through_inner_steps: GradientRule,
    tasks: int,
    outer: Learner,
) -> MetaTrainer:
    """Learns parameters from which a few training steps solve a new task (MAML).

    Every step copies the start parameters to each task, trains each copy on batches of its own task, and moves the
    start down the gradient of the average validation loss after that training.

    Example:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from meta_learn_lib.training.learners import Sgd
        >>> from meta_learn_lib.training.models import from_loss
        >>> from meta_learn_lib.training.rules import Backprop
        >>> from meta_learn_lib.training.trainers import SecondOrder, learn_the_start
        >>> def loss(params, batch):
        ...     x, y = batch
        ...     return jnp.mean((x @ params["w"] - y) ** 2)
        >>> maml = learn_the_start(
        ...     training=from_loss(lambda params, hyperparameters, batch, key: loss(params, batch)),
        ...     validation_loss=loss,
        ...     hyperparameters={},
        ...     learned={},
        ...     inner=Sgd(learning_rate=0.1, weight_decay=0.0, momentum=0.0),
        ...     inner_steps=5,
        ...     order=SecondOrder(),
        ...     through_inner_steps=Backprop(),
        ...     tasks=4,
        ...     outer=Sgd(learning_rate=0.01, weight_decay=0.0, momentum=0.0),
        ... )
        >>> state = maml.init({"w": jnp.ones(3)}, jax.random.key(0))
        >>> x = jax.random.normal(jax.random.key(1), (4, 5, 8, 3))
        >>> state, logs = maml.step(state, (x, x[..., 0]), (x[:, 0], x[:, 0, :, 0]))
        >>> logs["training_loss"].shape
        (4, 5)

    Args:
        training: What to train: ``from_loss(...)`` or a ``Recurrent``. Memory that goes on carries over the inner
            steps of a task, never from one task to another.
        validation_loss: ``validation_loss(params, batch) -> loss``, evaluated at the adapted parameters.
        hyperparameters: Name and first value of every number your training loss reads.
        learned: Hyperparameters to learn together with the start, such as the inner ``"learning_rate"``, and the range
            each one stays in. ``{}`` learns the start alone.
        inner: The optimizer that adapts to a task. It starts afresh for every task.
        inner_steps: Number of training steps on a task.
        order: ``SecondOrder()`` for MAML, ``FirstOrder()`` for the cheaper first-order version.
        through_inner_steps: How the gradient travels through the inner steps. ``Backprop()`` is right for almost every
            model; a forward rule keeps an influence as large as the parameters squared.
        tasks: Number of tasks in a step.
        outer: The optimizer of the start and of the learned hyperparameters.

    Returns:
        A ``MetaTrainer`` with ``init`` and ``step``. In ``step``, the training batches have leading axes
        ``(tasks, inner_steps)`` and the validation batches ``(tasks,)``.

    Raises:
        ValueError: If ``learned`` or ``hyperparameters`` holds a name that cannot be used.

    References:
        Finn, Abbeel and Levine, `Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks
        <https://arxiv.org/abs/1703.03400>`_, 2017.
    """
    targets = checked_names(hyperparameters, learned) | {PARAMS}

    def program_of(params: PyTree) -> Term[tuple[()], tuple[()]]:
        stored_optimizer = optimizer_of(learner=inner, trained=(frozenset({PARAMS}), Stored()), prefix="")
        outer_optimizer = optimizer_of(learner=outer, trained=(targets, Fresh()), prefix=OUTER_PREFIX)
        match order:
            case FirstOrder():
                inner_optimizer = first_order(stored_optimizer)
            case SecondOrder():
                inner_optimizer = stored_optimizer
        training_step = (loss_of(training, params, hyperparameters) >> log("training_loss") >> seed()).learn(
            inner_optimizer
        )
        followed = with_gradient_rule(
            term=training_step,
            rule=through_inner_steps,
            targets=targets,
            states=states_of(training, inner_optimizer),
            memory=THROUGH_TRAINING,
        ).rename(((BATCH, TRAINING_BATCH),))
        adapted = followed.scan(to_scan=frozenset({TRAINING_BATCH}), length=inner_steps) >> drop()
        one_task = (adapted >> validated(validation_loss, params)).reset(
            to_reset=inner_optimizer.state | RESTARTED | {THROUGH_TRAINING, noise_of(THROUGH_TRAINING)},
            prng="task_starts",
            schedule=Always(),
        )
        all_tasks = one_task.batch(
            to_map=frozenset({TRAINING_BATCH, VALIDATION_BATCH, KEY, STARTS, "task_starts"}),
            size=tasks,
            shared_gradient=SummedInside(),
        ) >> average()
        return (all_tasks >> seed()).learn(kept_in_range(outer_optimizer, learned))

    advance = advanced_by(program_of)
    return MetaTrainer(
        init=started_with(program_of),
        step=lambda state, training_batches, validation_batches: advance(
            state,
            {TRAINING_BATCH: training_batches, VALIDATION_BATCH: validation_batches},
        ),
    )
