from collections.abc import Callable
import jax
import jax.numpy as jnp

from meta_learn_lib.environment.env import Env

type Weights = dict[str, jax.Array]


def weights_of(record: Env) -> Weights:
    matrices = {name: record.linears[name].weight for name in ("W", "U", "V")}
    offsets = {name: record.biases[name] for name in ("b", "c")}
    return matrices | offsets


def rnn_loss(weights: Weights, xs: jax.Array, ys: jax.Array) -> jax.Array:
    def one_example(x: jax.Array, y: jax.Array) -> jax.Array:
        h = jnp.zeros(weights["b"].shape)
        for x_now in x:
            h = jnp.tanh(weights["W"] @ h + weights["U"] @ x_now + weights["b"])
        return -jax.nn.log_softmax(weights["V"] @ h + weights["c"])[y]

    return jnp.mean(jax.vmap(one_example)(xs, ys))


def norm(gradient: Weights) -> jax.Array:
    return jnp.sqrt(sum(jnp.sum(g**2) for g in gradient.values()))


def validation_loss_after_sgd(
    learning_rate: jax.Array,
    weight_decay: jax.Array,
    weights: Weights,
    clip: Callable[[Weights, jax.Array], tuple[Weights, jax.Array]],
    clip_average: jax.Array,
    training: tuple[jax.Array, jax.Array],
    validation: tuple[jax.Array, jax.Array],
) -> jax.Array:
    for xs, ys in zip(*training):
        gradient = jax.grad(rnn_loss)(weights, xs, ys)
        gradient, clip_average = clip(gradient, clip_average)
        weights = {name: w - learning_rate * (gradient[name] + weight_decay * w) for name, w in weights.items()}
    return rnn_loss(weights, *validation)
