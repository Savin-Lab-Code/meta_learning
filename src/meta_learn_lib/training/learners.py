from dataclasses import dataclass

from ..choices.initializers import Constant
from ..choices.momenta import Momentum
from ..choices.starters import Start
from ..environment.optimizer import Optimizer
from ..library.optimizers import adam, exponentiated_gradient_descent, sgd, sgd_normalized

LEARNER_NUMBERS = frozenset({"learning_rate", "weight_decay", "momentum"})


@dataclass(frozen=True)
class Sgd:
    """Stochastic gradient descent with weight decay and heavy-ball momentum.

    One step is ``v = momentum * v + gradient + weight_decay * params`` followed by
    ``params = params - learning_rate * v``.

    Used as the ``inner`` learner, each of the three numbers can be learned while training: name it in ``learned``.

    Attributes:
        learning_rate: Size of a step.
        weight_decay: Pull of the parameters towards zero. ``0.0`` turns it off.
        momentum: How much of the last step is kept. ``0.0`` turns it off.
    """

    learning_rate: float
    weight_decay: float
    momentum: float


@dataclass(frozen=True)
class SgdNormalized:
    """Stochastic gradient descent on the gradient divided by its norm.

    The gradient of all parameters together is scaled to length one before weight decay and momentum are applied, so
    the learning rate alone sets how far a step goes.

    Attributes:
        learning_rate: Size of a step.
        weight_decay: Pull of the parameters towards zero. ``0.0`` turns it off.
        momentum: How much of the last step is kept. ``0.0`` turns it off.
    """

    learning_rate: float
    weight_decay: float
    momentum: float


@dataclass(frozen=True)
class Adam:
    """Adam with decoupled weight decay (AdamW).

    When you differentiate through Adam, as an ``inner`` learner does, choose ``epsilon_root`` above zero. With
    ``epsilon_root=0.0`` the derivative of the square root is infinite wherever a gradient is exactly zero, and the
    hypergradient becomes NaN.

    Attributes:
        learning_rate: Size of a step.
        weight_decay: Pull of the parameters towards zero, applied outside the moments. ``0.0`` turns it off.
        momentum: Decay of the running mean of the gradient, often written ``b1``. A common choice is ``0.9``.
        second_momentum: Decay of the running mean of the squared gradient, ``b2``. A common choice is ``0.999``.
        epsilon: Added to the denominator, outside the square root. A common choice is ``1e-8``.
        epsilon_root: Added inside the square root. ``0.0`` is fine when nothing differentiates through the optimizer.
    """

    learning_rate: float
    weight_decay: float
    momentum: float
    second_momentum: float
    epsilon: float
    epsilon_root: float


@dataclass(frozen=True)
class ExponentiatedGradient:
    """Multiplicative updates: every number is multiplied by the exponential of its step.

    A number never changes sign and never leaves zero. That makes it a natural ``outer`` learner for positive
    hyperparameters such as a learning rate, which it moves by a factor rather than by an amount.

    Attributes:
        learning_rate: Size of a step in log space.
        weight_decay: Constant added to the gradient of every number. ``0.0`` turns it off.
        momentum: Decay of the running mean of the gradient. ``0.0`` turns it off.
        momentum_kind: How the gradients are averaged. ``HeavyBall()`` sums them, each older one multiplied by
            ``momentum`` once more. ``AdamMoments(b2, eps, eps_root)`` averages them and divides by the root of their
            averaged squares, as Adam does.
    """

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
