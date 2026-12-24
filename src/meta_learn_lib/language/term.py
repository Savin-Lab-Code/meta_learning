from dataclasses import dataclass
from typing import Callable
import jax

from ..category.lens import Lens
from ..category.writer import Writer
from ..environment.borrowed import Borrowed
from ..environment.env import Log, Par, St
from ..environment.learning_rule import LearningRule
from ..environment.optimizer import Optimizer
from ..environment.origin import Origin
from ..environment.reparametrization import Reparametrization
from ..environment.reset_schedule import ResetSchedule
from ..environment.shared_gradient import SharedGradient


class Term[X, Y]:
    def __rshift__[A, B, C](f: "Term[A, B]", g: "Term[B, C]") -> "Term[A, C]":
        return Then(f, g)

    def __matmul__[A, B, C, D](f: "Term[A, B]", g: "Term[C, D]") -> "Term[tuple[A, C], tuple[B, D]]":
        return Tensor(f, g)

    def rename(self, transpositions: tuple[tuple[str, str], ...]) -> "Term[X, Y]":
        return Rename(self, transpositions)

    def reparam(self, reparametrization: Reparametrization) -> "Term[X, Y]":
        return Reparam(self, reparametrization)

    def reset(self, to_reset: frozenset[str], prng: str, schedule: ResetSchedule) -> "Term[X, Y]":
        return Reset(self, to_reset, prng, schedule)

    def scan(self, to_scan: frozenset[str], length: int) -> "Term[X, Y]":
        return Scan(self, to_scan, length)

    def batch(self, to_map: frozenset[str], size: int, shared_gradient: SharedGradient) -> "Term[X, Y]":
        return Batch(self, to_map, size, shared_gradient)

    def learn(self, opt: Optimizer) -> "Term[X, Y]":
        return Learn(opt, self)

    def borrow(self, borrowed: Borrowed) -> "Term[X, Y]":
        return Borrow(borrowed, self)

    def gradient(self, learning_rule: LearningRule[X, Y]) -> "Term[X, Y]":
        return Gradient(learning_rule, self)

    def per_task(self) -> "Term[X, Y]":
        return PerTask(self)


@dataclass(frozen=True)
class Cell[X, Y](Term[X, Y]):
    step: Callable[[Par, St, X], Writer[Log, tuple[St, Y]]]
    origin: Origin


@dataclass(frozen=True)
class Lift[X, Y](Term[X, Y]):
    lens: Lens[Log, X, X, Y, Y]


@dataclass(frozen=True)
class Source(Term[tuple[()], jax.Array]):
    name: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class Then[X, Y, Z](Term[X, Z]):
    f: Term[X, Y]
    g: Term[Y, Z]


@dataclass(frozen=True)
class Tensor[X, Y, U, V](Term[tuple[X, U], tuple[Y, V]]):
    f: Term[X, Y]
    g: Term[U, V]


@dataclass(frozen=True)
class Rename[X, Y](Term[X, Y]):
    cell: Term[X, Y]
    transpositions: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Reparam[X, Y](Term[X, Y]):
    cell: Term[X, Y]
    reparametrization: Reparametrization


@dataclass(frozen=True)
class Reset[X, Y](Term[X, Y]):
    cell: Term[X, Y]
    to_reset: frozenset[str]
    prng: str
    schedule: ResetSchedule


@dataclass(frozen=True)
class Scan[X, Y](Term[X, Y]):
    cell: Term[X, Y]
    to_scan: frozenset[str]
    length: int


@dataclass(frozen=True)
class Batch[X, Y](Term[X, Y]):
    cell: Term[X, Y]
    to_map: frozenset[str]
    size: int
    shared_gradient: SharedGradient


@dataclass(frozen=True)
class Learn[X, Y](Term[X, Y]):
    opt: Optimizer
    body: Term[X, Y]


@dataclass(frozen=True)
class Borrow[X, Y](Term[X, Y]):
    borrowed: Borrowed
    body: Term[X, Y]


@dataclass(frozen=True)
class Gradient[X, Y](Term[X, Y]):
    learning_rule: LearningRule[X, Y]
    cell: Term[X, Y]


@dataclass(frozen=True)
class PerTask[X, Y](Term[X, Y]):
    cell: Term[X, Y]
