import jax

from ..choices.activations import Activation, activation
from ..choices.initializers import LecunNormal, Zeros
from ..language.term import Term
from ..library.layers import bias, linear

TWO_LAYER_WEIGHTS = frozenset({"W1", "b1", "W2", "b2"})
FEEDFORWARD_CARRIED = frozenset[str]()


def dense(n_in: int, n: int, act: Activation, weights: str, offset: str) -> Term[jax.Array, jax.Array]:
    return (
        linear(
            n_in=n_in,
            n=n,
            weights=(weights, LecunNormal()),
        )
        >> bias(
            shape=(n,),
            offset=(offset, Zeros()),
        )
        >> activation(act)
    )


def two_layer_network(n_in: int, hidden: int, act: Activation) -> Term[jax.Array, jax.Array]:
    return dense(
        n_in=n_in,
        n=hidden,
        act=act,
        weights="W1",
        offset="b1",
    ) >> dense(
        n_in=hidden,
        n=hidden,
        act=act,
        weights="W2",
        offset="b2",
    )
