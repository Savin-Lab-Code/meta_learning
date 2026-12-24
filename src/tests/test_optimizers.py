import equinox as eqx
import jax
import jax.flatten_util
import jax.numpy as jnp
import pytest

from meta_learn_lib.choices.clips import HardClip
from meta_learn_lib.choices.initializers import Constant
from meta_learn_lib.choices.momenta import AdamMoments, HeavyBall
from meta_learn_lib.choices.starters import Fresh
from meta_learn_lib.environment.record import recordwise
from meta_learn_lib.environment.reset_schedule import Always
from meta_learn_lib.environment.shared_gradient import SummedInside
from meta_learn_lib.language.build import build
from meta_learn_lib.library.optimizers import (
    adam,
    exponentiated_gradient_descent,
    multiplicative_descent,
    projected,
    sgd,
    sgd_normalized,
    storing,
)
from meta_learn_lib.library.reparametrizations import gradient_clip

from .by_hand import rnn_loss, weights_of
from .small_programs import CARRIED, WEIGHTS, batched_rnn_loss, one_training_step, random_batches, rnn_cell, started

type Pairs = list[tuple[jax.Array, jax.Array]]

STEPS = 4
LR, WD, MOM = 0.1, 0.01, 0.9
B2, EPS, EPS_ROOT = 0.99, 1e-8, 1e-10
TRAINED = (WEIGHTS, Fresh())
LEARNING_RATE, WEIGHT_DECAY, MOMENTUM = ("lr", Constant(LR)), ("wd", Constant(WD)), ("mom", Constant(MOM))
ADAM_MOMENTS = AdamMoments(b2=B2, eps=EPS, eps_root=EPS_ROOT)

loss = batched_rnn_loss(rnn_cell, SummedInside())


def decayed_sum(values: list[jax.Array], decay: float) -> jax.Array:
    total = jnp.zeros_like(values[0])
    for value in values:
        total = decay * total + value
    return total


def adam_direction(gradients: list[jax.Array]) -> jax.Array:
    mean = decayed_sum(gradients, MOM) * (1 - MOM) / (1 - MOM ** len(gradients))
    square = decayed_sum([g**2 for g in gradients], B2) * (1 - B2) / (1 - B2 ** len(gradients))
    return mean / (jnp.sqrt(square + EPS_ROOT) + EPS)


def sgd_by_hand(pairs: Pairs) -> jax.Array:
    w, _ = pairs[-1]
    return w - LR * decayed_sum([g + WD * w for w, g in pairs], MOM)


def sgd_normalized_by_hand(pairs: Pairs) -> jax.Array:
    return sgd_by_hand([(w, g / (jnp.linalg.norm(g) + 1e-6)) for w, g in pairs])


def sgd_after_hard_clip_by_hand(pairs: Pairs) -> jax.Array:
    return sgd_by_hand([(w, g * jnp.minimum(1.0, 0.2 / jnp.linalg.norm(g))) for w, g in pairs])


def sgd_kept_in_range_by_hand(pairs: Pairs) -> jax.Array:
    return jnp.clip(sgd_by_hand(pairs), -0.3, 0.3)


def adam_by_hand(pairs: Pairs) -> jax.Array:
    w, _ = pairs[-1]
    return w - LR * (adam_direction([g for _, g in pairs]) + WD * w)


def multiplicative_by_hand(pairs: Pairs) -> jax.Array:
    w, _ = pairs[-1]
    return w * jnp.exp(-LR * decayed_sum([g + WD for _, g in pairs], MOM))


def exponentiated_gradient_by_hand(pairs: Pairs) -> jax.Array:
    w, _ = pairs[-1]
    return w * jnp.exp(-LR * adam_direction([g * jnp.sign(w) + WD for w, g in pairs]))


plain_sgd = sgd(
    trained=TRAINED,
    learning_rate=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    momentum=MOMENTUM,
    optstate="opt",
)
clipped_loss = loss.reparam(gradient_clip(names=WEIGHTS, kind=HardClip(threshold=0.2), memory="clip"))
clip_memory = storing(trained=(frozenset({"clip"}), Fresh()), optstate="clip_opt")
LEARNERS = {
    "sgd": plain_sgd,
    "sgd, normalized": sgd_normalized(
        trained=TRAINED,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        momentum=MOMENTUM,
        optstate="opt",
    ),
    "sgd after a hard clip": plain_sgd.tensor(clip_memory),
    "sgd kept in a range": projected(opt=plain_sgd, names=WEIGHTS, low=-0.3, high=0.3),
    "adam": adam(
        trained=TRAINED,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        momentum=MOMENTUM,
        optstate="opt",
        b2=B2,
        eps=EPS,
        eps_root=EPS_ROOT,
    ),
    "multiplicative": multiplicative_descent(
        trained=TRAINED,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        momentum=MOMENTUM,
        optstate="opt",
        momentum_kind=HeavyBall(),
    ),
    "exponentiated gradient": exponentiated_gradient_descent(
        trained=TRAINED,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        momentum=MOMENTUM,
        optstate="opt",
        momentum_kind=ADAM_MOMENTS,
    ),
}
BY_HAND = {
    "sgd": sgd_by_hand,
    "sgd, normalized": sgd_normalized_by_hand,
    "sgd after a hard clip": sgd_after_hard_clip_by_hand,
    "sgd kept in a range": sgd_kept_in_range_by_hand,
    "adam": adam_by_hand,
    "multiplicative": multiplicative_by_hand,
    "exponentiated gradient": exponentiated_gradient_by_hand,
}


@pytest.mark.parametrize("name", LEARNERS)
def test_an_optimizer_moves_the_weights_as_its_formula_says(name: str):
    given_loss = clipped_loss if name == "sgd after a hard clip" else loss
    step = one_training_step(given_loss, LEARNERS[name]).reset(to_reset=CARRIED, prng="resets", schedule=Always())
    program = step.scan(to_scan=frozenset({"x", "y"}), length=STEPS)
    parameters, state = started(program)
    data = random_batches(name="", leading=(STEPS,), number=1)
    everything = recordwise().mappend(parameters, data)
    (after, _), _ = eqx.filter_jit(build(program).step.arrow.run)((everything, (state, ()))).value
    found, _ = jax.flatten_util.ravel_pytree(weights_of(after))

    start, to_weights = jax.flatten_util.ravel_pytree(weights_of(state))
    weights = start
    pairs: Pairs = []
    for x, y in zip(data.data["x"], data.data["y"]):
        gradient, _ = jax.flatten_util.ravel_pytree(jax.grad(rnn_loss)(to_weights(weights), x, y))
        pairs.append((weights, gradient))
        weights = BY_HAND[name](pairs)
    assert jnp.max(jnp.abs(weights - start)) > 1e-2
    assert jnp.allclose(found, weights, rtol=0, atol=1e-12)
