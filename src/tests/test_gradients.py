import jax
import jax.flatten_util
import jax.numpy as jnp
import pytest

from meta_learn_lib.environment.env import Env
from meta_learn_lib.environment.record import keep_left, restrict_keys
from meta_learn_lib.environment.shared_gradient import SummedAfter, SummedInside
from meta_learn_lib.library.learning_rules import rtrl

from .by_hand import rnn_loss, weights_of
from .small_programs import (
    CELL_WEIGHTS,
    WEIGHTS,
    batched_rnn_loss,
    random_batches,
    rnn_cell,
    started,
    value_and_gradient,
)

rtrl_cell = rnn_cell.gradient(
    rtrl(
        targets=CELL_WEIGHTS,
        states=frozenset({"h"}),
        influence="influence",
    )
)
PROGRAMS = {
    "backpropagation, summed after": batched_rnn_loss(rnn_cell, SummedAfter()),
    "backpropagation, summed inside": batched_rnn_loss(rnn_cell, SummedInside()),
    "rtrl, summed after": batched_rnn_loss(rtrl_cell, SummedAfter()),
    "rtrl, summed inside": batched_rnn_loss(rtrl_cell, SummedInside()),
}


@pytest.mark.parametrize("name", PROGRAMS)
def test_the_gradient_equals_the_gradient_of_a_hand_written_rnn(name: str):
    program = PROGRAMS[name]
    parameters, state = started(program)
    data = random_batches(name="", leading=(), number=1)
    value, gradient = value_and_gradient(program, parameters, state, data)
    true_value, true_gradient = jax.value_and_grad(rnn_loss)(weights_of(parameters), data.data["x"], data.data["y"])
    assert jnp.allclose(value, true_value, rtol=1e-12)
    for weight, found in weights_of(gradient).items():
        assert jnp.max(jnp.abs(true_gradient[weight])) > 1e-3
        assert jnp.allclose(found, true_gradient[weight], rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", PROGRAMS)
def test_the_second_derivative_is_the_same_taken_forward_and_backward(name: str):
    program = PROGRAMS[name]
    parameters, state = started(program)
    data = random_batches(name="", leading=(), number=1)
    start, to_weights = jax.flatten_util.ravel_pytree(restrict_keys(WEIGHTS)(parameters))

    def gradient_at(vector: jax.Array) -> jax.Array:
        moved: Env = keep_left(to_weights(vector), parameters)
        _, gradient = value_and_gradient(program, moved, state, data)
        return jax.flatten_util.ravel_pytree(restrict_keys(WEIGHTS)(gradient))[0]

    forward, backward = jax.jacfwd(gradient_at)(start), jax.jacrev(gradient_at)(start)
    assert jnp.max(jnp.abs(forward)) > 1e-3
    assert jnp.allclose(forward, backward, rtol=0, atol=1e-12)
    assert jnp.allclose(forward, forward.T, rtol=0, atol=1e-12)
