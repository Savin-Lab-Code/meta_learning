from dataclasses import dataclass


@dataclass
class SlurmParams:
    memory: str
    time: str
    cpu: int
    gpu: int
    log_dir: str
    skip_python_env_install: bool
    comment: str


ONLY_HYDRA_READER = {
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
}
