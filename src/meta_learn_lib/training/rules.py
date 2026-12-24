from dataclasses import dataclass

from ..choices.products import ProbeStep
from ..choices.step_changes import StepChange
from ..environment.learning_rule import LearningRule
from ..language.term import Term
from ..library.learning_rules import changed, finite_difference, rtrl, uoro
from ..utility.distributions import SAMPLER


@dataclass(frozen=True)
class Backprop: ...


@dataclass(frozen=True)
class Rtrl: ...


@dataclass(frozen=True)
class Uoro:
    distribution: SAMPLER


@dataclass(frozen=True)
class Changed:
    of: "ForwardRule"
    changes: tuple[StepChange, ...]


@dataclass(frozen=True)
class Measured:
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
