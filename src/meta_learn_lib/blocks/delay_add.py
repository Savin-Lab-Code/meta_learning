import jax

from ..choices.reductions import PerExample
from ..language.term import Term
from ..library.layers import source
from ..library.losses import cross_entropy
from ..library.wiring import paired


def delay_add_step(
    recurrent: Term[jax.Array, jax.Array],
    readout: Term[jax.Array, jax.Array],
    name: str,
    target: str,
    label_mask: float,
) -> Term[tuple[()], tuple[jax.Array, jax.Array]]:
    return paired(
        main=source(name=name, shape=(2,)) >> recurrent >> readout,
        other=source(name=target, shape=(2,)),
    ) >> cross_entropy(
        mask_value=label_mask,
        reduction=PerExample(),
    )
