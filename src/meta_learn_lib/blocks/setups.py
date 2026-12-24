from dataclasses import replace
import jax

from ..choices.starters import Fresh, Start
from ..choices.summaries import Values
from ..data.streams import DataStream
from ..environment.learning_rule import LearningRule
from ..environment.optimizer import Optimizer
from ..environment.reset_schedule import Always
from ..environment.shared_gradient import SharedGradient, SummedInside
from ..language.layout import layout
from ..language.term import Term
from ..library.layers import observed
from ..library.losses import log_labeled_mean, masked_mean
from ..library.validation import validation
from ..library.wiring import drop, log, seed
from ..runner.run import Experiment
from ..utility.util import prefixed
from .inner_steps import InnerSteps, Once, Repeated
from .names import LOSS, RESETS, TEST_LOSS, TEST_PREFIX, TRAIN_PREFIX, VALIDATION_PREFIX


def batched_loss[X, Y](
    example: Term[X, Y],
    mapped: frozenset[str],
    size: int,
    shared_gradient: SharedGradient,
    reduce: Term[Y, jax.Array],
) -> Term[X, jax.Array]:
    return example.batch(to_map=mapped, size=size, shared_gradient=shared_gradient) >> reduce >> log(LOSS)


def held_out_pass[X, Y](
    body: Term[X, Y],
    trained: tuple[frozenset[str], Start],
    to_reset: frozenset[str],
    prng: str,
    own: frozenset[str],
    prefix: str,
) -> Term[X, Y]:
    return validation(
        body=body,
        trained=trained,
        to_reset=to_reset,
        prng=prng,
    ).rename(
        prefixed(
            names=own,
            prefix=prefix,
        )
    )


def pooled_pass[X, Y](
    body: Term[X, Y],
    batches: int,
    reduce: Term[Y, jax.Array],
    trained: tuple[frozenset[str], Start],
    to_reset: frozenset[str],
    prng: str,
    own: frozenset[str],
    prefix: str,
) -> Term[X, jax.Array]:
    return (
        validation(
            body=body,
            trained=trained,
            to_reset=to_reset,
            prng=prng,
        ).scan(
            to_scan=frozenset(layout(body)),
            length=batches,
        )
        >> reduce
        >> log(LOSS)
    ).rename(
        prefixed(
            names=own,
            prefix=prefix,
        )
    )


def baseline(
    training: Term[tuple[()], jax.Array],
    validation: Term[tuple[()], jax.Array],
    test: Term[tuple[()], jax.Array],
    weights: frozenset[str],
    train_to_reset: frozenset[str],
    validation_to_reset: frozenset[str],
    test_to_reset: frozenset[str],
    train_own: frozenset[str],
    validation_own: frozenset[str],
    test_own: frozenset[str],
    learner: Optimizer,
) -> Term[tuple[()], tuple[()]]:
    return (
        held_out_pass(
            body=test,
            trained=(weights, Fresh()),
            to_reset=test_to_reset,
            prng=RESETS,
            own=test_own,
            prefix=TEST_PREFIX,
        )
        >> drop()
        >> (training >> seed())
        .learn(learner)
        .reset(
            to_reset=train_to_reset,
            prng=RESETS,
            schedule=Always(),
        )
        .rename(
            prefixed(
                names=train_own,
                prefix=TRAIN_PREFIX,
            )
        )
        >> held_out_pass(
            body=validation,
            trained=(weights, Fresh()),
            to_reset=validation_to_reset,
            prng=RESETS,
            own=validation_own,
            prefix=VALIDATION_PREFIX,
        )
        >> drop()
    )


def oho(
    training: Term[tuple[()], jax.Array],
    validation: Term[tuple[()], jax.Array],
    test: Term[tuple[()], jax.Array],
    weights: frozenset[str],
    train_to_reset: frozenset[str],
    validation_to_reset: frozenset[str],
    test_to_reset: frozenset[str],
    train_own: frozenset[str],
    validation_own: frozenset[str],
    test_own: frozenset[str],
    targets: frozenset[str],
    inner: Optimizer,
    inner_steps: InnerSteps,
    rule: LearningRule[tuple[()], tuple[()]],
    after_step: Term[tuple[()], tuple[()]],
    meta: Optimizer,
) -> Term[tuple[()], tuple[()]]:
    learned = (training >> seed()).learn(inner)
    match inner_steps:
        case Once():
            tracked = (
                learned.gradient(rule)
                .reset(
                    to_reset=train_to_reset,
                    prng=RESETS,
                    schedule=Always(),
                )
                .rename(
                    prefixed(
                        names=train_own,
                        prefix=TRAIN_PREFIX,
                    )
                )
            )
        case Repeated(times):
            restarted = learned.reset(
                to_reset=train_to_reset,
                prng=RESETS,
                schedule=Always(),
            ).rename(
                prefixed(
                    names=train_own,
                    prefix=TRAIN_PREFIX,
                )
            )
            tracked = (
                restarted.scan(
                    to_scan=frozenset(layout(restarted)),
                    length=times,
                ).gradient(rule)
                >> drop()
            )
    return (
        held_out_pass(
            body=test,
            trained=(weights, Fresh()),
            to_reset=test_to_reset,
            prng=RESETS,
            own=test_own,
            prefix=TEST_PREFIX,
        )
        >> drop()
        >> observed(
            names=targets,
            logs=(("hyperparameter", Values()),),
        )
        >> tracked
        >> after_step
        >> held_out_pass(
            body=validation,
            trained=(weights, Fresh()),
            to_reset=validation_to_reset,
            prng=RESETS,
            own=validation_own,
            prefix=VALIDATION_PREFIX,
        )
        >> seed()
    ).learn(meta)


def windowed_loss[X](losses: Term[X, tuple[jax.Array, jax.Array]]) -> Term[X, jax.Array]:
    return losses >> log_labeled_mean(LOSS) >> masked_mean()


def evaluated_once[Y, Z](
    training: Experiment[Y],
    program: Term[tuple[()], Z],
    stream: DataStream,
) -> Experiment[Z]:
    return replace(
        training,
        program=program,
        streams=(stream,),
        steps_per_call=1,
        calls=1,
        must_stay_finite=frozenset({TEST_LOSS}),
        checkpoint_every=0,
        samplers=(),
    )


def whole_pool_test[X, Y](
    example: Term[X, Y],
    mapped: frozenset[str],
    batch: int,
    batches: int,
    reduce: Term[Y, jax.Array],
    weights: frozenset[str],
    to_reset: frozenset[str],
    own: frozenset[str],
) -> Term[X, jax.Array]:
    return pooled_pass(
        body=example.batch(
            to_map=mapped,
            size=batch,
            shared_gradient=SummedInside(),
        ),
        batches=batches,
        reduce=reduce,
        trained=(weights, Fresh()),
        to_reset=to_reset,
        prng=RESETS,
        own=own,
        prefix=TEST_PREFIX,
    )
