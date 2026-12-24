from dataclasses import dataclass

from ..choices.initializers import Constant
from ..choices.momenta import Momentum
from ..choices.starters import Start
from ..environment.optimizer import Optimizer
from ..library.optimizers import adam, exponentiated_gradient_descent, sgd, sgd_normalized

LEARNER_NUMBERS = frozenset({"learning_rate", "weight_decay", "momentum"})


@dataclass(frozen=True)
class Sgd:
    learning_rate: float
    weight_decay: float
    momentum: float


@dataclass(frozen=True)
class SgdNormalized:
    learning_rate: float
    weight_decay: float
    momentum: float


@dataclass(frozen=True)
class Adam:
    learning_rate: float
    weight_decay: float
    momentum: float
    second_momentum: float
    epsilon: float
    epsilon_root: float


@dataclass(frozen=True)
class ExponentiatedGradient:
    learning_rate: float
    weight_decay: float
    momentum: float
    momentum_kind: Momentum


type Learner = Sgd | SgdNormalized | Adam | ExponentiatedGradient


def optimizer_of(learner: Learner, trained: tuple[frozenset[str], Start], prefix: str) -> Optimizer:
    learning_rate = (prefix + "learning_rate", Constant(learner.learning_rate))
    weight_decay = (prefix + "weight_decay", Constant(learner.weight_decay))
    momentum = (prefix + "momentum", Constant(learner.momentum))
    optstate = prefix + "optimizer"
    match learner:
        case Sgd():
            return sgd(
                trained=trained,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                momentum=momentum,
                optstate=optstate,
            )
        case SgdNormalized():
            return sgd_normalized(
                trained=trained,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                momentum=momentum,
                optstate=optstate,
            )
        case Adam():
            return adam(
                trained=trained,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                momentum=momentum,
                b2=learner.second_momentum,
                eps=learner.epsilon,
                eps_root=learner.epsilon_root,
                optstate=optstate,
            )
        case ExponentiatedGradient():
            return exponentiated_gradient_descent(
                trained=trained,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                momentum=momentum,
                momentum_kind=learner.momentum_kind,
                optstate=optstate,
            )
