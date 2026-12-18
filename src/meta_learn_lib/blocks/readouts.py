import jax

from ..choices.initializers import LecunNormal, Zeros
from ..language.term import Term
from ..library.layers import bias, linear

READOUT_WEIGHTS = frozenset({"V", "c"})


def linear_readout(n_in: int, classes: int) -> Term[jax.Array, jax.Array]:
    return linear(
        n_in=n_in,
        n=classes,
        weights=("V", LecunNormal()),
    ) >> bias(
        shape=(classes,),
        offset=("c", Zeros()),
    )
