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
    low: float
    high: float


@dataclass(frozen=True)
class SecondOrder: ...


@dataclass(frozen=True)
class FirstOrder: ...


class TrainingState(eqx.Module):
    parameters: Env
    state: Env

    @property
    def params(self) -> PyTree:
        return self.state.arrays[PARAMS]

    @property
    def hyperparameters(self) -> dict[str, jax.Array]:
        numbers = keep_left(self.state, self.parameters).scalars
        return {name: value for name, value in numbers.items() if not name.startswith(OUTER_PREFIX)}


@dataclass(frozen=True)
class Trainer:
    init: Callable[[PyTree, jax.Array], TrainingState]
    step: Callable[[TrainingState, PyTree], tuple[TrainingState, Logs]]


@dataclass(frozen=True)
class MetaTrainer:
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
