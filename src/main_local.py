import argparse
import os
import random
import string
import jax

from meta_learn_lib import configs
from meta_learn_lib.runner.checkpoints import FileCheckpoints
from meta_learn_lib.runner.logs import logging_to
from meta_learn_lib.runner.run import Trial, evaluate, run


def main(config_name: str, cache_dir: str, run_id: str) -> None:
    jax.config.update("jax_compilation_cache_dir", os.path.expanduser(cache_dir))
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

    trial = getattr(configs, config_name)
    checkpoints = FileCheckpoints(directory=os.path.join(trial.training.checkpoint_root, run_id))
    print(f"Run id {run_id}.")
    with logging_to(trial.training.logs, run_id, trial.training.log_title) as logging:
        trained = run(trial.training, checkpoints, logging)
        evaluate(trial.evaluation, trained, logging)


if __name__ == "__main__":
    trials = sorted(name for name, value in vars(configs).items() if isinstance(value, Trial))
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-name", required=True, choices=trials, help="A Trial in meta_learn_lib/configs.py")
    parser.add_argument("--cache-dir", required=True, help="JAX persistent compilation cache directory")
    parser.add_argument(
        "--run-id",
        default="".join(random.choices(string.ascii_lowercase + string.digits, k=8)),
        help="Run to resume; a new random id when left out",
    )
    args = parser.parse_args()
    main(
        config_name=args.config_name,
        cache_dir=args.cache_dir,
        run_id=args.run_id,
    )
