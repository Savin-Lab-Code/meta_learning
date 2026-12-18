import jax

from ..choices.initializers import Zeros
from ..choices.starters import Stored
from ..language.term import Term
from ..library.feedback import memory_scan

MEMSCAN_MEMORY = frozenset({"M"})


def memscan_features(
    inner: Term[jax.Array, jax.Array],
    inputs: Term[tuple[()], jax.Array],
    slots: int,
    cell: int,
) -> Term[tuple[()], jax.Array]:
    return memory_scan(
        inner=inner,
        inputs=inputs,
        slots=slots,
        cell_shape=(cell,),
        memory=("M", Zeros(), Stored()),
    )
