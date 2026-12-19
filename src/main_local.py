import ast
import inspect
import os
import random
import string
from collections.abc import Mapping
from dataclasses import field, make_dataclass
from typing import Any
import hydra
import jax
from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig

from meta_learn_lib import configs
from meta_learn_lib.runner.checkpoints import FileCheckpoints
from meta_learn_lib.logs.logs import logging_to
from meta_learn_lib.runner.run import Trial, evaluate, run

STATEMENTS = ast.parse(inspect.getsource(configs)).body


def names_set_by(statement: ast.stmt) -> list[str]:
    match statement:
        case ast.Assign(targets=targets):
            return [node.id for target in targets for node in ast.walk(target) if isinstance(node, ast.Name)]
        case ast.AnnAssign(target=ast.Name(id=name)):
            return [name]
        case _:
            return []


def configs_with(values: Mapping[str, object]) -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": configs.__name__, "__package__": configs.__package__}
    for statement in STATEMENTS:
        exec(compile(ast.Module([statement], []), inspect.getfile(configs), "exec"), namespace)
        namespace.update({name: values[name] for name in names_set_by(statement) if name in values})
    return namespace


NUMBERS = {
    name: vars(configs)[name]
    for statement in STATEMENTS
    for name in names_set_by(statement)
    if type(vars(configs)[name]) in (bool, int, float, str)
}
TRIALS = sorted(name for name, value in vars(configs).items() if isinstance(value, Trial))

store = ConfigStore.instance()
for name in TRIALS:
    store.store(group="trial", name=name, package="_global_", node={"trial": name})
store.store(
    name="knobs",
    node={
        "defaults": [
            {"trial": "???"},
            {"override hydra/job_logging": "disabled"},
            {"override hydra/hydra_logging": "disabled"},
            "_self_",
        ],
        "cache_dir": "???",
        "run_id": None,
        "numbers": make_dataclass(
            "Numbers",
            [(name, type(value), field(default=value)) for name, value in NUMBERS.items()],
        ),
        "hydra": {"run": {"dir": "."}, "output_subdir": None},
    },
)


@hydra.main(version_base=None, config_path=None, config_name="knobs")
def main(config: DictConfig) -> None:
    jax.config.update("jax_compilation_cache_dir", os.path.expanduser(config.cache_dir))
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

    changed = {name: value for name, value in config.numbers.items() if value != NUMBERS[name]}
    trial: Trial = configs_with(values=changed)[config.trial]
    new_run_id = "".join(random.choices(string.ascii_lowercase + string.digits, k=8))
    run_id = new_run_id if config.run_id is None else config.run_id
    checkpoints = FileCheckpoints(directory=os.path.join(trial.training.checkpoint_root, run_id))
    print(f"Run id {run_id}.")
    with logging_to(trial.training.logs, run_id, trial.training.log_title) as logging:
        trained = run(trial.training, checkpoints, logging)
        evaluate(trial.evaluation, trained, logging)


if __name__ == "__main__":
    main()
