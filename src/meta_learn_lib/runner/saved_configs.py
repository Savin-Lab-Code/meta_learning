import tempfile
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
import clearml
from hydra import compose
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from .knobs import store_knobs


def save_config(config: DictConfig, name: str, project: str, tag: str, also: Mapping[str, object]) -> str:
    saver = clearml.Task.init(
        project_name=project,
        task_name=f"save_{name}",
        task_type=clearml.TaskTypes.data_processing,
        auto_connect_arg_parser=False,
        auto_connect_frameworks=False,
        auto_resource_monitoring=False,
        output_uri=True,
        reuse_last_task_id=False,
    )
    version = clearml.OutputModel(task=saver, name=name, tags=[tag])
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / f"{name}.yaml"
        OmegaConf.save(OmegaConf.masked_copy(config, [str(key) for key in config if str(key) not in also]), file)
        version.update_weights(weights_filename=str(file), async_enable=False)
    version.publish()
    saver.close()
    return version.id


def saved_config(
    project: str,
    tag: str,
    config_id: str | None,
    config_name: str | None,
) -> clearml.InputModel | None:
    match (config_id, config_name):
        case (None, None):
            return None
        case (str(), None):
            return clearml.InputModel(model_id=config_id)
        case (None, str()):
            found = clearml.Model.query_models(project_name=project, model_name=config_name, tags=[tag])
            versions = [model for model in found if model.name == config_name]
            if not versions:
                raise ValueError(f"no saved config named {config_name} in project {project}")
            return clearml.InputModel(model_id=versions[0].id)
        case _:
            raise ValueError("config_id names one saved config, config_name the newest of a name: give one of the two")


def config_from_saved(
    configs: ModuleType,
    saved: clearml.InputModel,
    typed: DictConfig,
    also: Mapping[str, object],
) -> DictConfig:
    knobs = OmegaConf.to_container(OmegaConf.load(saved.get_local_copy()))
    if not isinstance(knobs, dict) or knobs["trial"] != typed.trial:
        raise ValueError(f"saved config {saved.id} is not for trial {typed.trial}")
    store_knobs(
        configs=configs,
        name="saved",
        also=also,
        changed={str(root): subtree for root, subtree in knobs.items() if root != "trial"},
    )
    return compose(config_name="saved", overrides=list(HydraConfig.get().overrides.task))


def record_saved_config(
    task: clearml.Task,
    saved: clearml.InputModel,
    config: DictConfig,
    id_knob: str,
    name_knob: str,
) -> None:
    task.connect(saved)
    task.set_configuration_object(
        name="OmegaConf",
        config_text=OmegaConf.to_yaml(config),
        config_type="OmegaConf YAML",
    )
    task.set_parameter(f"Hydra/{id_knob}", saved.id)
    task.delete_parameter(f"Hydra/{name_knob}", force=True)
