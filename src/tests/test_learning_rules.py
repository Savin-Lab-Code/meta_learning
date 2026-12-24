from collections.abc import Callable
import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from pyrsistent import pmap

from meta_learn_lib.choices.activations import Tanh
from meta_learn_lib.choices.initializers import Constant, Zeros
from meta_learn_lib.choices.norms import NoNorm
from meta_learn_lib.choices.starters import Fresh, Stored
from meta_learn_lib.environment.env import Env
from meta_learn_lib.environment.record import recordwise, restrict_keys
from meta_learn_lib.environment.shared_gradient import SharedGradient, SummedAfter, SummedInside
from meta_learn_lib.language.term import Term
from meta_learn_lib.lib_types import DATA, PRNG
from meta_learn_lib.library.layers import rnn, source
from meta_learn_lib.library.learning_rules import rflo, rtrl, truncated, uoro
from meta_learn_lib.library.optimizers import sgd
from meta_learn_lib.library.wiring import total
from meta_learn_lib.utility.distributions import SAMPLER, rademacher, uniform_unit
from meta_learn_lib.utility.util import to_vector

from .small_programs import (
    BATCH,
    CELL_WEIGHTS,
    HIDDEN,
    INPUTS,
    WEIGHTS,
    batched_rnn_loss,
    one_training_step,
    random_batches,
    rnn_cell,
    started,
    train_then_validate,
    value_and_gradient,
)

LEAK = 0.6
STEPS = 6
DRAWS = 20_000
STATE = frozenset({"h"})
INPUT = jax.random.normal(jax.random.key(1), (BATCH, STEPS, INPUTS))

leaky_cell = source("x", (INPUTS,)) >> rnn(
    n_in=INPUTS,
    n=HIDDEN,
    act=Tanh(),
    w_rec="W",
    w_in="U",
    offset="b",
    normalization=("ln", NoNorm()),
    time_constant=("alpha", Constant(LEAK)),
    hidden=("h", Zeros(), Stored()),
)


def scanned(cell: Term[tuple[()], jax.Array], length: int) -> Term[tuple[()], jax.Array]:
    return cell.scan(to_scan=frozenset({"x"}), length=length)


def summed_over_batch(
    example: Term[tuple[()], jax.Array],
    shared_gradient: SharedGradient,
) -> Term[tuple[()], jax.Array]:
    mapped = frozenset({"x", "h", "influence", "aux", "noise"})
    return example.batch(to_map=mapped, size=BATCH, shared_gradient=shared_gradient) >> total()


def vector(record: Env) -> jax.Array:
    return to_vector(restrict_keys(CELL_WEIGHTS)(record)).vector


def kept(h: jax.Array) -> jax.Array:
    return h


def gradient_by_hand(
    parameters: Env,
    chunks: int,
    between_chunks: Callable[[jax.Array], jax.Array],
    into_tanh: Callable[[jax.Array], jax.Array],
) -> jax.Array:
    def one_example(weights: Env, xs: jax.Array) -> jax.Array:
        W, U, b = weights.linears["W"].weight, weights.linears["U"].weight, weights.biases["b"]
        h, summed = jnp.zeros(HIDDEN), jnp.zeros(())
        for chunk in jnp.split(xs, chunks):
            h = between_chunks(h)
            for x in chunk:
                h = (1 - LEAK) * h + LEAK * jnp.tanh(W @ into_tanh(h) + U @ x + b)
                summed += jnp.sum(h)
        return summed

    def whole_batch(weights: Env) -> jax.Array:
        return jnp.sum(jnp.stack([one_example(weights, xs) for xs in INPUT]))

    return vector(eqx.filter_grad(whole_batch)(parameters))


@pytest.mark.parametrize("shared_gradient", [SummedAfter(), SummedInside()], ids=["summed after", "summed inside"])
@pytest.mark.parametrize(("chunks", "length"), [(1, 6), (2, 3), (3, 2), (6, 1)])
def test_truncated_cuts_the_gradient_between_chunks_and_nowhere_else(
    chunks: int,
    length: int,
    shared_gradient: SharedGradient,
):
    chunk = scanned(leaky_cell, length).gradient(truncated(states=STATE))
    program = summed_over_batch(scanned(chunk, chunks), shared_gradient)
    parameters, state = started(program)
    data = Env(data=pmap({"x": DATA(INPUT.reshape(BATCH, chunks, length, INPUTS))}))
    _, gradient = value_and_gradient(program, parameters, state, data)
    cut = gradient_by_hand(parameters, chunks, jax.lax.stop_gradient, kept)
    uncut = gradient_by_hand(parameters, chunks, kept, kept)
    assert jnp.allclose(vector(gradient), cut, rtol=0, atol=1e-12)
    assert jnp.allclose(cut, uncut) == (chunks == 1)


@pytest.mark.parametrize("shared_gradient", [SummedAfter(), SummedInside()], ids=["summed after", "summed inside"])
def test_rflo_keeps_the_leak_and_drops_the_recurrent_weights_from_the_gradient(shared_gradient: SharedGradient):
    rule = rflo(targets=CELL_WEIGHTS, states=STATE, influence="influence", decay="alpha")
    program = summed_over_batch(scanned(leaky_cell.gradient(rule), STEPS), shared_gradient)
    parameters, state = started(program)
    _, gradient = value_and_gradient(program, parameters, state, Env(data=pmap({"x": DATA(INPUT)})))
    without_recurrence = gradient_by_hand(parameters, 1, kept, jax.lax.stop_gradient)
    assert jnp.allclose(vector(gradient), without_recurrence, rtol=0, atol=1e-12)
    assert not jnp.allclose(without_recurrence, gradient_by_hand(parameters, 1, kept, kept), rtol=1e-2)


@pytest.mark.parametrize("shared_gradient", [SummedAfter(), SummedInside()], ids=["summed after", "summed inside"])
def test_one_influence_per_example_equals_one_over_the_whole_batch(shared_gradient: SharedGradient):
    rule = rtrl(targets=CELL_WEIGHTS, states=STATE, influence="influence")
    per_example = summed_over_batch(scanned(leaky_cell.gradient(rule), STEPS), shared_gradient)
    batched_cell = leaky_cell.batch(to_map=frozenset({"x", "h"}), size=BATCH, shared_gradient=shared_gradient)
    whole_batch = scanned(batched_cell.gradient(rule), STEPS) >> total()
    for program, inputs, rows in (
        (per_example, INPUT, (BATCH, HIDDEN)),
        (whole_batch, INPUT.swapaxes(0, 1), (BATCH * HIDDEN,)),
    ):
        parameters, state = started(program)
        _, gradient = value_and_gradient(program, parameters, state, Env(data=pmap({"x": DATA(inputs)})))
        assert state.influences["influence"].shape == (*rows, vector(parameters).size)
        assert jnp.allclose(vector(gradient), gradient_by_hand(parameters, 1, kept, kept), rtol=0, atol=1e-12)


def average_and_error(draws: jax.Array) -> tuple[jax.Array, jax.Array]:
    return jnp.mean(draws, axis=0), jnp.std(draws, axis=0) / jnp.sqrt(len(draws))


@pytest.mark.parametrize("distribution", [rademacher, uniform_unit])
def test_uoro_over_an_rnn_is_right_on_average(distribution: SAMPLER):
    rule = uoro(targets=CELL_WEIGHTS, states=STATE, distribution=distribution, aux="aux", prng="noise")
    program = summed_over_batch(scanned(leaky_cell.gradient(rule), STEPS), SummedInside())
    parameters, state = started(program)
    data = Env(data=pmap({"x": DATA(INPUT)}))

    def gradient_of_draw(noise: jax.Array) -> jax.Array:
        _, gradient = value_and_gradient(program, parameters, Env.prngs["noise"].set(state, PRNG(noise)), data)
        return vector(gradient)

    draws = jax.vmap(gradient_of_draw)(jax.random.split(jax.random.key(2), (DRAWS, BATCH)))
    average, error = average_and_error(draws)
    true = gradient_by_hand(parameters, 1, kept, kept)
    without_influence = gradient_by_hand(parameters, STEPS, jax.lax.stop_gradient, kept)
    assert jnp.all(jnp.abs(average - true) < 5 * error)
    assert jnp.any(jnp.abs(average - without_influence) > 50 * error)


def test_uoro_over_training_is_right_on_average():
    hyperparameters = frozenset({"lr", "wd"})
    learner = sgd(
        trained=(WEIGHTS, Fresh()),
        learning_rate=("lr", Constant(0.3)),
        weight_decay=("wd", Constant(0.01)),
        momentum=("mom", Constant(0.0)),
        optstate="opt",
    )
    loss = batched_rnn_loss(rnn_cell, SummedInside())
    step = one_training_step(loss, learner)
    rule = uoro(targets=hyperparameters, states=WEIGHTS, distribution=rademacher, aux="aux", prng="noise")
    data = recordwise().mappend(
        random_batches(name="train_", leading=(4,), number=1),
        random_batches(name="val_", leading=(), number=2),
    )

    def over_training(one_step: Term[tuple[()], tuple[()]]) -> tuple[Term[tuple[()], jax.Array], Env, Env]:
        program = train_then_validate(step=one_step, steps=4, validation=loss)
        parameters, state = started(program)
        return program, parameters, state

    def hypergradient(program: Term[tuple[()], jax.Array], parameters: Env, state: Env) -> jax.Array:
        _, gradient = value_and_gradient(program, parameters, state, data)
        return jnp.array([gradient.scalars["lr"], gradient.scalars["wd"]])

    noisy, parameters, state = over_training(step.gradient(rule))

    def hypergradient_of_draw(noise: jax.Array) -> jax.Array:
        return hypergradient(noisy, parameters, Env.prngs["noise"].set(state, PRNG(noise)))

    draws = jax.vmap(hypergradient_of_draw)(jax.random.split(jax.random.key(2), DRAWS))
    average, error = average_and_error(draws)
    exact, exact_parameters, exact_state = over_training(step)
    last_step, last_parameters, last_state = over_training(step.gradient(truncated(states=WEIGHTS)))
    true = hypergradient(exact, exact_parameters, exact_state)
    without_influence = hypergradient(last_step, last_parameters, last_state)
    assert jnp.all(jnp.abs(average - true) < 5 * error)
    assert jnp.any(jnp.abs(average - without_influence) > 10 * error)
