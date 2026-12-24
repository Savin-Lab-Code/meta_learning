"""Learn hyperparameters while you train, and other gradients through training, in JAX.

Start with ``tune_while_training``, ``learn_the_start`` or ``train``. To build your own program from parts, see
``meta_learn_lib.terms``.
"""

import warnings

from .utility import pytree as _pytree  # noqa: F401

warnings.filterwarnings("ignore", message="Could not resolve the type hint", category=UserWarning)
warnings.filterwarnings("ignore", message="Could not determine whether", category=UserWarning)

from . import terms
from .choices.momenta import AdamMoments, HeavyBall
from .choices.products import Absolute, Relative
from .choices.step_changes import Damped, Mixed
from .training.learners import Adam, ExponentiatedGradient, Sgd, SgdNormalized
from .training.models import (
    EachAlone,
    GoesOn,
    OneStep,
    Recurrent,
    StartsOver,
    Steps,
    Together,
    from_loss,
)
from .training.rules import Backprop, Changed, Measured, Rtrl, Uoro
from .training.trainers import (
    FirstOrder,
    MetaTrainer,
    Range,
    SecondOrder,
    Trainer,
    TrainingState,
    learn_the_start,
    train,
    tune_while_training,
)
from .utility.distributions import rademacher, uniform_unit

__all__ = [
    "Absolute",
    "Adam",
    "AdamMoments",
    "Backprop",
    "Changed",
    "Damped",
    "EachAlone",
    "ExponentiatedGradient",
    "FirstOrder",
    "GoesOn",
    "HeavyBall",
    "Measured",
    "MetaTrainer",
    "Mixed",
    "OneStep",
    "Range",
    "Recurrent",
    "Relative",
    "Rtrl",
    "SecondOrder",
    "Sgd",
    "SgdNormalized",
    "StartsOver",
    "Steps",
    "Together",
    "Trainer",
    "TrainingState",
    "Uoro",
    "from_loss",
    "learn_the_start",
    "rademacher",
    "terms",
    "train",
    "tune_while_training",
    "uniform_unit",
]
