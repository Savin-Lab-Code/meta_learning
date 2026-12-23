from typing import Callable

from ..choices.starters import Start, starter
from ..environment.borrowed import Borrowed
from ..environment.env import Par
from ..environment.origin import Origin
from ..environment.record import restrict_keys
from ..environment.reset_schedule import Always
from ..language.term import Term
from ..lib_types import PRNG


def validation[X, Y](
    body: Term[X, Y],
    trained: tuple[frozenset[str], Start],
    to_reset: frozenset[str],
    prng: str,
) -> Term[X, Y]:
    names, start_kind = trained
    only_trained = restrict_keys(names)

    def origin(init_body: Callable[[Callable[[str], PRNG]], Par]) -> Origin:
        return starter(start_kind, lambda key: only_trained(init_body(key)), only_trained)

    return body.reset(to_reset, prng, Always()).borrow(Borrowed(names, origin))
