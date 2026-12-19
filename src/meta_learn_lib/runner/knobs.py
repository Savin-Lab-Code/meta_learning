import ast
import inspect
from collections.abc import Mapping
from dataclasses import field, make_dataclass
from types import ModuleType
from typing import Any
from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig

from .run import Trial


def names_set_by(statement: ast.stmt) -> list[str]:
    match statement:
        case ast.Assign(targets=targets):
            return [node.id for target in targets for node in ast.walk(target) if isinstance(node, ast.Name)]
        case ast.AnnAssign(target=ast.Name(id=name)):
            return [name]
        case _:
            return []


def top_level_names(configs: ModuleType) -> list[str]:
    return [name for statement in ast.parse(inspect.getsource(configs)).body for name in names_set_by(statement)]


def numbers_of(configs: ModuleType) -> dict[str, bool | int | float | str]:
    return {
        name: vars(configs)[name]
        for name in top_level_names(configs)
        if type(vars(configs)[name]) in (bool, int, float, str)
    }


def store_knobs(configs: ModuleType, name: str, also: Mapping[str, object]) -> None:
    numbers = numbers_of(configs)
    pieces = [piece for piece in top_level_names(configs) if piece not in numbers]
    store = ConfigStore.instance()
    for trial in sorted(found for found, value in vars(configs).items() if isinstance(value, Trial)):
        store.store(group="trial", name=trial, package="_global_", node={"trial": trial})
    store.store(
        name=name,
        node={
            "defaults": [
                {"trial": "???"},
                {"override hydra/job_logging": "disabled"},
                {"override hydra/hydra_logging": "disabled"},
                "_self_",
            ],
            **also,
            "numbers": make_dataclass(
                "Numbers",
                [(number, type(value), field(default=value)) for number, value in numbers.items()],
            ),
            "swap": make_dataclass(
                "Swap",
                [(piece, str | None, field(default=None)) for piece in pieces],
            ),
            "hydra": {"run": {"dir": "."}, "output_subdir": None},
        },
    )


def trial_with_knobs(configs: ModuleType, config: DictConfig) -> Trial:
    numbers = numbers_of(configs)
    values = {name: value for name, value in config.numbers.items() if value != numbers[name]}
    swaps = {name: other for name, other in config.swap.items() if other is not None}
    namespace: dict[str, Any] = {"__name__": configs.__name__, "__package__": configs.__package__}
    for statement in ast.parse(inspect.getsource(configs)).body:
        exec(compile(ast.Module([statement], []), inspect.getfile(configs), "exec"), namespace)
        set_here = names_set_by(statement)
        not_above = {name: swaps[name] for name in set_here if name in swaps and swaps[name] not in namespace}
        if not_above:
            raise KeyError(f"not set above the name it replaces in {configs.__name__}: {not_above}")
        namespace.update({name: values[name] for name in set_here if name in values})
        namespace.update({name: namespace[swaps[name]] for name in set_here if name in swaps})
    return namespace[config.trial]
