import jax

from ..choices.reductions import PerExample
from ..language.term import Term
from ..library.layers import source
from ..library.losses import cross_entropy_with_integer_labels
from ..library.wiring import paired


def classifier(
    features: Term[tuple[()], jax.Array],
    readout: Term[jax.Array, jax.Array],
    target: str,
    label_mask: float,
) -> Term[tuple[()], tuple[jax.Array, jax.Array]]:
    return paired(
        main=features >> readout,
        other=source(name=target, shape=()),
    ) >> cross_entropy_with_integer_labels(
        mask_value=label_mask,
        reduction=PerExample(),
    )
