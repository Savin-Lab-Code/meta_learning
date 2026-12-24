from collections.abc import Mapping
import jax
from jaxtyping import PyTree
from pyrsistent import pmap

from ..environment.env import Env, Par, St
from ..environment.record import fold, recordwise
from ..lib_types import DATA
from .build import build
from .term import Term


def run_once[Y](
    program: Term[tuple[()], Y],
    parameters: Par,
    state: St,
    data: Mapping[str, PyTree],
) -> tuple[St, Y, dict[str, jax.Array]]:
    inputs = Env(data=pmap({name: DATA(value) for name, value in data.items()}))
    result = build(program).step.arrow.run((recordwise().mappend(parameters, inputs), (state, ())))
    (next_state, output), _ = result.value
    return next_state, output, dict(fold(result.log).arrays)
