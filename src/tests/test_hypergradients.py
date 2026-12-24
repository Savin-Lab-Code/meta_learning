import jax
import jax.numpy as jnp
import pytest

from meta_learn_lib.choices.clips import SoftNormClip
from meta_learn_lib.choices.initializers import Constant
from meta_learn_lib.choices.products import Relative
from meta_learn_lib.choices.starters import Fresh
from meta_learn_lib.environment.record import recordwise
from meta_learn_lib.environment.shared_gradient import SummedAfter, SummedInside
from meta_learn_lib.library.learning_rules import finite_difference, rtrl
from meta_learn_lib.library.optimizers import sgd, storing
from meta_learn_lib.library.reparametrizations import gradient_clip

from .by_hand import norm, validation_loss_after_sgd, weights_of
from .small_programs import (
    CELL_WEIGHTS,
    WEIGHTS,
    batched_rnn_loss,
    one_training_step,
    random_batches,
    rnn_cell,
    started,
    train_then_validate,
    value_and_gradient,
)

HYPERPARAMETERS = frozenset({"lr", "wd"})
CLIP = SoftNormClip(bound=1.0, ema_decay=0.9, headroom=1.0, init_ema=0.1, eps_root=1e-8)

sgd_learner = sgd(
    trained=(WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(0.3)),
    weight_decay=("wd", Constant(0.01)),
    momentum=("mom", Constant(0.0)),
    optstate="opt",
)
learner_with_clip_average = sgd_learner.tensor(storing(trained=(frozenset({"clip"}), Fresh()), optstate="clip_opt"))

rtrl_cell = rnn_cell.gradient(rtrl(targets=CELL_WEIGHTS, states=frozenset({"h"}), influence="influence"))
inner_losses = {
    "backpropagation": batched_rnn_loss(rnn_cell, SummedAfter()),
    "backpropagation, summed inside": batched_rnn_loss(rnn_cell, SummedInside()),
    "rtrl": batched_rnn_loss(rtrl_cell, SummedAfter()),
    "rtrl, summed inside": batched_rnn_loss(rtrl_cell, SummedInside()),
}
clipped_loss = inner_losses["backpropagation"].reparam(gradient_clip(names=WEIGHTS, kind=CLIP, memory="clip"))


def over_training(states: frozenset[str]):
    return rtrl(targets=HYPERPARAMETERS, states=states, influence="influence_of_hyperparameters")


def no_clip(gradient, average):
    return gradient, average


def soft_norm_clip(gradient, average):
    size = norm(gradient)
    clipped = {name: g / jnp.sqrt(average**2 + size**2 + 1e-8) for name, g in gradient.items()}
    return clipped, 0.9 * average + 0.1 * jnp.sqrt(size**2 + 1e-8)


def found_and_true(step, steps: int, clip, clip_average: float):
    program = train_then_validate(step=step, steps=steps, validation=inner_losses["backpropagation"])
    parameters, state = started(program)
    training = random_batches(name="train_", leading=(steps,), number=1)
    validation = random_batches(name="val_", leading=(), number=2)
    _, gradient = value_and_gradient(program, parameters, state, recordwise().mappend(training, validation))
    truth = jax.grad(validation_loss_after_sgd, argnums=(0, 1))(
        jnp.asarray(0.3),
        jnp.asarray(0.01),
        weights_of(state),
        clip,
        jnp.asarray(clip_average),
        (training.data["train_x"], training.data["train_y"]),
        (validation.data["val_x"], validation.data["val_y"]),
    )
    return jnp.array([gradient.scalars["lr"], gradient.scalars["wd"]]), jnp.array(truth)


@pytest.mark.parametrize("steps", [1, 2, 4])
@pytest.mark.parametrize("inner", inner_losses)
@pytest.mark.parametrize("outer", ["backpropagation", "rtrl"])
def test_the_hypergradient_equals_the_hand_written_one(inner: str, outer: str, steps: int):
    step = one_training_step(inner_losses[inner], sgd_learner)
    match outer:
        case "rtrl":
            step = step.gradient(over_training(states=WEIGHTS))
    found, true = found_and_true(step, steps, no_clip, 0.0)
    assert jnp.min(jnp.abs(true)) > 1e-6
    assert jnp.allclose(found, true, rtol=1e-10)


def test_finite_difference_comes_close_to_the_exact_hypergradient():
    rule = finite_difference(rule=over_training(states=WEIGHTS), epsilon=1e-3, step=Relative())
    step = one_training_step(inner_losses["backpropagation"], sgd_learner).gradient(rule)
    found, true = found_and_true(step, 4, no_clip, 0.0)
    assert jnp.allclose(found, true, rtol=1e-4)
    assert not jnp.allclose(found, true, rtol=1e-12)


def test_rtrl_must_track_the_running_average_of_a_clip():
    tracked = one_training_step(clipped_loss, learner_with_clip_average).gradient(
        over_training(states=WEIGHTS | {"clip"})
    )
    left_out = one_training_step(clipped_loss, learner_with_clip_average).gradient(over_training(states=WEIGHTS))
    found, true = found_and_true(tracked, 4, soft_norm_clip, 0.1)
    without, _ = found_and_true(left_out, 4, soft_norm_clip, 0.1)
    unclipped, _ = found_and_true(one_training_step(inner_losses["backpropagation"], sgd_learner), 4, no_clip, 0.0)
    assert jnp.allclose(found, true, rtol=1e-10)
    assert not jnp.allclose(without, true, rtol=1e-6)
    assert not jnp.allclose(unclipped, true, rtol=1e-2)


def test_a_clip_on_the_validation_gradient_only_scales_the_hypergradient():
    validation = inner_losses["backpropagation"]
    clip = gradient_clip(names=WEIGHTS, kind=CLIP, memory="validation_clip")
    step = one_training_step(validation, sgd_learner).gradient(over_training(states=WEIGHTS))
    data = recordwise().mappend(
        random_batches(name="train_", leading=(4,), number=1),
        random_batches(name="val_", leading=(), number=2),
    )
    plain = train_then_validate(step=step, steps=4, validation=validation)
    clipped = train_then_validate(step=step, steps=4, validation=validation.reparam(clip))
    parameters, state = started(plain)
    clipped_parameters, clipped_state = started(clipped)
    _, gradient = value_and_gradient(plain, parameters, state, data)
    _, clipped_gradient = value_and_gradient(clipped, clipped_parameters, clipped_state, data)
    next_average = jnp.asarray(clipped_gradient.optstates["validation_clip"])
    size = (next_average - 0.9 * 0.1) / 0.1
    scale = 1.0 / jnp.sqrt(0.1**2 + size**2)
    influence = "influence_of_hyperparameters"
    assert clipped_state.influences[influence].shape == state.influences[influence].shape
    for name in HYPERPARAMETERS:
        assert jnp.allclose(clipped_gradient.scalars[name], scale * gradient.scalars[name], rtol=1e-10)
    assert abs(scale - 1.0) > 0.1
