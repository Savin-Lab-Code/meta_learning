import os
import random
import string
from dataclasses import dataclass
import hydra
import jax
from omegaconf import MISSING, DictConfig

from meta_learn_lib import configs
from meta_learn_lib.runner.checkpoints import FileCheckpoints
from meta_learn_lib.logs.logs import logging_to
from meta_learn_lib.runner.knobs import store_knobs, trial_with_knobs
from meta_learn_lib.runner.run import evaluate, run


@dataclass
class Args:
    cache_dir: str
    run_id: str | None


store_knobs(
    configs=configs,
    name="knobs",
    also={
        "args": Args(
            cache_dir=MISSING,
            run_id=None,
        ),
    },
    changed={},
)


@hydra.main(version_base=None, config_path=None, config_name="knobs")
def main(config: DictConfig) -> None:
    jax.config.update("jax_compilation_cache_dir", os.path.expanduser(config.args.cache_dir))
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

    trial = trial_with_knobs(configs=configs, config=config)
    new_run_id = "".join(random.choices(string.ascii_lowercase + string.digits, k=8))
    run_id = new_run_id if config.args.run_id is None else config.args.run_id
    checkpoints = FileCheckpoints(directory=os.path.join(trial.training.checkpoint_root, run_id))
    print(f"Run id {run_id}.")
    with logging_to(trial.training.logs, run_id, trial.training.log_title) as logging:
        trained = run(trial.training, checkpoints, logging)
        evaluate(trial.evaluation, trained, logging)


if __name__ == "__main__":
    main()
