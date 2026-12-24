from dataclasses import dataclass

from ..choices.products import ProbeStep
from ..choices.step_changes import StepChange
from ..environment.learning_rule import LearningRule
from ..language.term import Term
from ..library.learning_rules import changed, finite_difference, rtrl, uoro
from ..utility.distributions import SAMPLER


@dataclass(frozen=True)
class Backprop:
    """Ordinary backpropagation through the steps that are run together.

    The gradient stops where the steps stop: a model whose memory goes on from batch to batch gets truncated
    backpropagation through time, cut at the batch edges.
    """


@dataclass(frozen=True)
class Rtrl:
    """Real-time recurrent learning: carries the exact influence of the learned numbers forward in time.

    The influence is a matrix with one row for each tracked number and one column for each learned number. Nothing has
    to be stored for later, and nothing is cut off, so it sees through any number of steps. Its cost is the size of
    that matrix, which makes it the right choice for a few learned numbers, such as a learning rate, and the wrong one
    for learning a whole set of weights.
    """


@dataclass(frozen=True)
class Uoro:
    """Unbiased online recurrent optimization: a noisy stand-in for ``Rtrl`` with a tiny memory.

    Two vectors replace the influence matrix. A single gradient is noisy, but the average over the noise is the exact
    ``Rtrl`` gradient.

    Attributes:
        distribution: Draws the noise, as ``distribution(key, shape)``. Its entries must be independent with mean zero
            and variance one, or the gradient is biased. ``rademacher`` draws plus or minus one with equal chance,
            ``uniform_unit`` draws from a uniform distribution. Both qualify.

    References:
        Tallec and Ollivier, `Unbiased Online Recurrent Optimization <https://arxiv.org/abs/1702.05043>`_, 2017.
    """

    distribution: SAMPLER


@dataclass(frozen=True)
class Changed:
    """A forward rule whose influence is damped, averaged or held back.

    The changes are applied in the order given, and the order matters.

    Attributes:
        of: The rule to change.
        changes: For example ``(Damped(mu=1e-4), Mixed(beta=0.1))``. ``Damped(mu)`` takes ``mu`` times the old
            influence off at every step. ``Mixed(beta)`` keeps ``beta`` times the new influence plus ``1 - beta`` times
            the old one.
    """

    of: "ForwardRule"
    changes: tuple[StepChange, ...]


@dataclass(frozen=True)
class Measured:
    """A forward rule that measures how the influence moves with finite differences.

    Instead of second derivatives, the training step is run twice for every learned number, a little ahead and a
    little behind.

    Attributes:
        of: The rule to measure for.
        epsilon: How far ahead and behind to step. A common choice is ``1e-3``.
        step: ``Relative()`` scales ``epsilon`` by ``(1 + norm(state)) / norm(direction)``, so the same value works for
            small and large states. ``Absolute()`` uses ``epsilon`` as it is.
    """

    of: "ForwardRule"
    epsilon: float
    step: ProbeStep


type ForwardRule = Rtrl | Uoro | Changed | Measured
type GradientRule = Backprop | ForwardRule


def noise_of(memory: str) -> str:
    return memory + "_noise"


def learning_rule[X, Y](
    rule: ForwardRule,
    targets: frozenset[str],
    states: frozenset[str],
    memory: str,
) -> LearningRule[X, Y]:
    match rule:
        case Rtrl():
            return rtrl(targets=targets, states=states, influence=memory)
        case Uoro(distribution):
            return uoro(
                targets=targets,
                states=states,
                distribution=distribution,
                aux=memory,
                prng=noise_of(memory),
            )
        case Changed(of, changes):
            return changed(rule=learning_rule(of, targets, states, memory), changes=changes)
        case Measured(of, epsilon, step):
            return finite_difference(rule=learning_rule(of, targets, states, memory), epsilon=epsilon, step=step)


def with_gradient_rule[X, Y](
    term: Term[X, Y],
    rule: GradientRule,
    targets: frozenset[str],
    states: frozenset[str],
    memory: str,
) -> Term[X, Y]:
    match rule:
        case Backprop():
            return term
        case Rtrl() | Uoro() | Changed() | Measured():
            return term.gradient(learning_rule(rule, targets, states, memory))
