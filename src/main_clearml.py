import os
import random
import string
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
import clearml
import hydra
import jax
from hydra import compose
from hydra.core.hydra_config import HydraConfig
from omegaconf import MISSING, DictConfig, OmegaConf

from meta_learn_lib import configs
from meta_learn_lib.runner.checkpoints import ClearmlCheckpoints, FileCheckpoints, FromScratch, FromTask
from meta_learn_lib.logs.logs import ClearmlLog, logging_to
from meta_learn_lib.runner.knobs import store_knobs, trial_with_knobs
from meta_learn_lib.runner.run import evaluate, run


@dataclass
class Args:
    cache_dir: str
    project: str
    name: str | None
    jitter: bool
    live_curves: bool
    queue: str | None
    draft: bool
    config_id: str | None
    config_name: str | None
    save_as: str | None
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
            name=None,
            jitter=True,
            live_curves=True,
            queue=None,
            draft=False,
            config_id=None,
            config_name=None,
            save_as=None,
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
def main(typed_config: DictConfig) -> None:
    def knob_name(override: str) -> str:
        return override.lstrip("+~").partition("=")[0]

    match (typed_config.args.config_id, typed_config.args.config_name):
        case (None, None):
            saved = None
        case (str() as saved_id, None):
            saved = clearml.InputModel(model_id=saved_id)
        case (None, str() as saved_name):
            found = clearml.Model.query_models(
                project_name=typed_config.args.project,
                model_name=saved_name,
                tags=["config"],
            )
            versions = [model for model in found if model.name == saved_name]
            if not versions:
                raise ValueError(f"no saved config named {saved_name} in project {typed_config.args.project}")
            saved = clearml.InputModel(model_id=versions[0].id)
        case _:
            raise ValueError("config_id names one saved config, config_name the newest of a name: give one of the two")
    typed = list(HydraConfig.get().overrides.task)
    typed_names = {knob_name(override) for override in typed}
    saved_lines = [] if saved is None else Path(saved.get_local_copy()).read_text().splitlines()
    knobs = [*(line for line in saved_lines if knob_name(line) not in typed_names), *typed]
    config = compose(config_name="knobs", overrides=knobs)

    jax.config.update("jax_compilation_cache_dir", os.path.expanduser(config.args.cache_dir))
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

    if config.args.queue is not None and config.args.draft:
        raise ValueError("queue sends the task to run, draft only makes it: give one of the two")
    trial = trial_with_knobs(configs=configs, config=config)

    if config.args.save_as is not None:
        saver = clearml.Task.init(
            project_name=config.args.project,
            task_name=f"save_{config.args.save_as}",
            task_type=clearml.TaskTypes.data_processing,
            auto_connect_arg_parser=False,
            auto_connect_frameworks=False,
            auto_resource_monitoring=False,
            output_uri=True,
            reuse_last_task_id=False,
        )
        to_save = [override for override in knobs if not knob_name(override).startswith(("args.", "slurm."))]
        version = clearml.OutputModel(task=saver, name=config.args.save_as, tags=["config"])
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / f"{config.args.save_as}.txt"
            file.write_text("".join(override + "\n" for override in to_save))
            version.update_weights(weights_filename=str(file), async_enable=False)
        version.publish()
        saver.close()
        print(f"Saved config {config.args.save_as} is {version.id}.")
        return

    if config.args.jitter:
        time.sleep(random.Random().uniform(1, 60))
    new_name = "".join(random.choices(string.ascii_lowercase + string.digits, k=8))
    task = clearml.Task.init(
        project_name=config.args.project,
        task_name=new_name if config.args.name is None else config.args.name,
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
        reuse_last_task_id=False,
        continue_last_task=0,
    )
    task.connect(OmegaConf.to_container(config.slurm), name="slurm")
    if saved is not None:
        task.connect(saved)
        task.set_configuration_object(
            name="OmegaConf",
            config_text=OmegaConf.to_yaml(config),
            config_type="OmegaConf YAML",
        )
        task.set_parameter("Hydra/args.config_id", saved.id)
        task.delete_parameter("Hydra/args.config_name", force=True)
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
    logs = (*trial.training.logs, ClearmlLog(task=task)) if config.args.live_curves else trial.training.logs
    with logging_to(logs, task.id, trial.training.log_title) as logging:
        trained = run(trial.training, checkpoints, logging)
        evaluate(trial.evaluation, trained, logging)


if __name__ == "__main__":
    main()
