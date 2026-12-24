from collections.abc import Callable
import equinox as eqx
import jax
import pytest
from pyrsistent import pmap

from meta_learn_lib.choices.activations import Tanh, activation
from meta_learn_lib.choices.initializers import Constant
from meta_learn_lib.choices.starters import Fresh
from meta_learn_lib.environment.env import Env
from meta_learn_lib.environment.record import recordwise, restrict_keys
from meta_learn_lib.environment.shared_gradient import SharedGradient, SummedAfter, SummedInside
from meta_learn_lib.language.build import build
from meta_learn_lib.language.term import Term
from meta_learn_lib.lib_types import DATA
from meta_learn_lib.library.layers import conv2d, source
from meta_learn_lib.library.learning_rules import rtrl
from meta_learn_lib.library.optimizers import sgd
from meta_learn_lib.library.wiring import total
from meta_learn_lib.utility.util import to_vector

from .small_programs import (
    WEIGHTS,
    batched_rnn_loss,
    one_training_step,
    random_batches,
    rnn_cell,
    started,
    train_then_validate,
    value_and_gradient,
)

type Run = Callable[[Term[tuple[()], jax.Array], Env, Env, Env], tuple[jax.Array, Env]]

FEW, MANY = 8, 64
CHANNELS = 32
IMAGE = (CHANNELS, 4, 4)

loss = batched_rnn_loss(rnn_cell, SummedInside())
training_step = one_training_step(
    loss,
    sgd(
        trained=(WEIGHTS, Fresh()),
        learning_rate=("lr", Constant(0.3)),
        weight_decay=("wd", Constant(0.01)),
        momentum=("mom", Constant(0.0)),
        optstate="opt",
    ),
)
STEP = {
    "backpropagation": training_step,
    "rtrl": training_step.gradient(
        rtrl(targets=frozenset({"lr", "wd"}), states=WEIGHTS, influence="influence_of_hyperparameters")
    ),
}
CARRIED_BY_STEP = {
    "backpropagation": WEIGHTS,
    "rtrl": frozenset({"influence_of_hyperparameters"}),
}


def value_and_last_state(
    program: Term[tuple[()], jax.Array],
    parameters: Env,
    state: Env,
    data: Env,
) -> tuple[jax.Array, Env]:
    everything = recordwise().mappend(parameters, data)
    (after, value), _ = build(program).step.arrow.run((everything, (state, ()))).value
    return value, after


def work_bytes(run: Run, program: Term[tuple[()], jax.Array], parameters: Env, state: Env, data: Env) -> int:
    compiled = eqx.filter_jit(run, donate="none").lower(program, parameters, state, data).compile()
    return compiled.compiled.memory_analysis().temp_size_in_bytes


def bytes_per_training_step(run: Run, outer: str) -> tuple[float, int]:
    def bytes_for(steps: int) -> tuple[int, int]:
        program = train_then_validate(step=STEP[outer], steps=steps, validation=loss)
        parameters, state = started(program)
        data = recordwise().mappend(
            random_batches(name="train_", leading=(steps,), number=1),
            random_batches(name="val_", leading=(), number=2),
        )
        carried = to_vector(restrict_keys(CARRIED_BY_STEP[outer])(state)).vector
        return work_bytes(run, program, parameters, state, data), carried.nbytes

    few, carried = bytes_for(FEW)
    many, _ = bytes_for(MANY)
    assert few > 0
    return (many - few) / (MANY - FEW), carried


@pytest.mark.parametrize("outer", STEP)
def test_running_forward_only_does_not_keep_every_step(outer: str):
    growth, carried = bytes_per_training_step(value_and_last_state, outer)
    assert growth < carried


@pytest.mark.parametrize("outer", STEP)
def test_running_backward_does_keep_every_step(outer: str):
    growth, carried = bytes_per_training_step(value_and_gradient, outer)
    assert growth >= carried


def bytes_per_example(shared_gradient: SharedGradient) -> tuple[float, int]:
    kernel = conv2d(
        c_in=CHANNELS,
        c_out=CHANNELS,
        kernel_size=3,
        stride=1,
        padding=1,
        use_bias=False,
        weights="K",
    )
    example = source("x", IMAGE) >> kernel >> activation(Tanh())

    def bytes_for(size: int) -> tuple[int, int]:
        program = example.batch(to_map=frozenset({"x"}), size=size, shared_gradient=shared_gradient) >> total()
        parameters, state = started(program)
        images = Env(data=pmap({"x": DATA(jax.random.normal(jax.random.key(1), (size, *IMAGE)))}))
        weights = parameters.convs["K"].weight
        return work_bytes(value_and_gradient, program, parameters, state, images), weights.nbytes

    few, weights = bytes_for(FEW)
    many, _ = bytes_for(MANY)
    assert few > 0
    return (many - few) / (MANY - FEW), weights


def test_summed_inside_makes_no_weight_gradient_per_example():
    growth, weights = bytes_per_example(SummedInside())
    assert growth < weights / 2


def test_summed_after_makes_one_weight_gradient_per_example():
    growth, weights = bytes_per_example(SummedAfter())
    assert growth >= weights
