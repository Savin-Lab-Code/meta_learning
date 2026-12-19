import os
import random
import string
import time
from dataclasses import dataclass
import clearml
import hydra
import jax
from omegaconf import MISSING, DictConfig, OmegaConf

from meta_learn_lib import configs
from meta_learn_lib.runner.checkpoints import ClearmlCheckpoints, FileCheckpoints, FromScratch, FromTask
from meta_learn_lib.logs.logs import logging_to
from meta_learn_lib.runner.knobs import store_knobs, trial_with_knobs
from meta_learn_lib.runner.run import evaluate, run


@dataclass
class Args:
    cache_dir: str
    project: str
    jitter: bool
    queue: str | None
    draft: bool
    start_from: str | None


@dataclass
class SlurmParams:
    memory: str
    time: str
    cpu: int
    gpu: int
    log_dir: str
    skip_python_env_install: bool
    comment: str


store_knobs(
    configs=configs,
    name="knobs",
    also={
        "args": Args(
            cache_dir=MISSING,
            project="temp",
            jitter=True,
            queue=None,
            draft=False,
            start_from=None,
        ),
        "slurm": SlurmParams(
            memory="16GB",
            time="03:00:00",
            cpu=4,
            gpu=1,
            log_dir="/scratch/wlp9800/logs",
            skip_python_env_install=True,
            comment="preemption=yes;requeue=true",
        ),
    },
)


@hydra.main(version_base=None, config_path=None, config_name="knobs")
def main(config: DictConfig) -> None:
    jax.config.update("jax_compilation_cache_dir", os.path.expanduser(config.args.cache_dir))
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

    if config.args.queue is not None and config.args.draft:
        raise ValueError("queue sends the task to run, draft only makes it: give one of the two")
    trial = trial_with_knobs(configs=configs, config=config)
    if config.args.jitter:
        time.sleep(random.Random().uniform(1, 60))

    task = clearml.Task.init(
        project_name=config.args.project,
        task_name="".join(random.choices(string.ascii_lowercase + string.digits, k=8)),
        task_type=clearml.TaskTypes.training,
        auto_resource_monitoring=False,
        auto_connect_frameworks={
            "hydra": True,
            "detect_repository": True,
            "matplotlib": False,
            "tensorflow": False,
            "tensorboard": False,
            "tfdefines": False,
            "pytorch": False,
            "xgboost": False,
            "scikit": False,
            "joblib": False,
            "fastai": False,
            "lightgbm": False,
            "megengine": False,
            "catboost": False,
            "gradio": False,
        },
        output_uri=True,
        continue_last_task=0,
    )
    task.connect(OmegaConf.to_container(config.slurm), name="slurm")
    if config.args.queue is not None or config.args.draft:
        task.execute_remotely(queue_name=config.args.queue, clone=False, exit_process=True)

    checkpoints = ClearmlCheckpoints(
        files=FileCheckpoints(directory=os.path.join(trial.training.checkpoint_root, task.id)),
        task=task,
        artifact="checkpoint",
        first_start=FromScratch()
        if config.args.start_from is None
        else FromTask(
            task=clearml.Task.get_task(task_id=config.args.start_from),
            artifact="checkpoint",
        ),
    )
    print(f"Run id {task.id}.")
    with logging_to(trial.training.logs, task.id, trial.training.log_title) as logging:
        trained = run(trial.training, checkpoints, logging)
        evaluate(trial.evaluation, trained, logging)


if __name__ == "__main__":
    main()
