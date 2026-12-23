import json
import os
import shutil
import tempfile
from dataclasses import dataclass, replace
from typing import overload
import clearml
import equinox as eqx
import jax
import jax.numpy as jnp
from plum import dispatch

from ..environment.env import Env
from ..environment.record import names, restrict_keys


@dataclass(frozen=True)
class Checkpoint:
    state: Env
    loader_position: dict[str, object]
    calls_done: int


@dataclass(frozen=True)
class Checkpoints: ...


@dataclass(frozen=True)
class NoCheckpoints(Checkpoints): ...


@dataclass(frozen=True)
class FileCheckpoints(Checkpoints):
    directory: str


@dataclass(frozen=True)
class StartingFrom(Checkpoints):
    state: Env


@dataclass(frozen=True)
class FromScratch: ...


@dataclass(frozen=True)
class FromTask:
    task: clearml.Task
    artifact: str


type FirstStart = FromScratch | FromTask


@dataclass(frozen=True)
class ClearmlCheckpoints(Checkpoints):
    files: FileCheckpoints
    task: clearml.Task
    artifact: str
    first_start: FirstStart


def keys_to_data(state: Env) -> Env:
    def convert(leaf: object) -> object:
        if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key):
            return jax.random.key_data(leaf)
        return leaf

    return jax.tree.map(convert, state)


def data_to_keys(state: Env, like: Env) -> Env:
    def convert(leaf: jax.Array, reference: object) -> jax.Array:
        if isinstance(reference, jax.ShapeDtypeStruct) and jnp.issubdtype(reference.dtype, jax.dtypes.prng_key):
            return jax.random.wrap_key_data(leaf)
        return leaf

    return jax.tree.map(convert, state, like)


@overload
def save(place: NoCheckpoints, checkpoint: Checkpoint) -> None:
    return None


@overload
def save(place: FileCheckpoints, checkpoint: Checkpoint) -> None:
    os.makedirs(place.directory, exist_ok=True)
    state_path = os.path.join(place.directory, "checkpoint.eqx")
    metadata_path = os.path.join(place.directory, "metadata.json")
    eqx.tree_serialise_leaves(state_path + ".tmp", keys_to_data(checkpoint.state))
    with open(metadata_path + ".tmp", "w") as file:
        json.dump({"calls_done": checkpoint.calls_done, "loader_position": checkpoint.loader_position}, file)
    os.replace(state_path + ".tmp", state_path)
    os.replace(metadata_path + ".tmp", metadata_path)


@overload
def save(place: StartingFrom, checkpoint: Checkpoint) -> None:
    return None


@overload
def save(place: ClearmlCheckpoints, checkpoint: Checkpoint) -> None:
    save(place.files, checkpoint)
    place.task.upload_artifact(
        name=place.artifact,
        artifact_object=place.files.directory,
        wait_on_upload=True,
    )


@overload
def save(place: Checkpoints, checkpoint: Checkpoint) -> None:
    raise TypeError(f"no way to save to {type(place).__name__}")


@dispatch
def save(place: Checkpoints, checkpoint: Checkpoint) -> None:
    raise TypeError(f"no way to save to {type(place).__name__}")


@overload
def latest(place: NoCheckpoints, start_shapes: Env, fresh: Checkpoint) -> Checkpoint:
    return fresh


@overload
def latest(place: FileCheckpoints, start_shapes: Env, fresh: Checkpoint) -> Checkpoint:
    state_path = os.path.join(place.directory, "checkpoint.eqx")
    metadata_path = os.path.join(place.directory, "metadata.json")
    if not os.path.exists(state_path) or not os.path.exists(metadata_path):
        return fresh
    saved = eqx.tree_deserialise_leaves(state_path, like=eqx.filter_eval_shape(keys_to_data, start_shapes))
    with open(metadata_path) as file:
        metadata = json.load(file)
    return Checkpoint(
        state=data_to_keys(saved, start_shapes),
        loader_position=metadata["loader_position"],
        calls_done=metadata["calls_done"],
    )


@overload
def latest(place: StartingFrom, start_shapes: Env, fresh: Checkpoint) -> Checkpoint:
    return replace(fresh, state=restrict_keys(names(start_shapes))(place.state))


@overload
def latest(place: ClearmlCheckpoints, start_shapes: Env, fresh: Checkpoint) -> Checkpoint:
    def unpacked(task: clearml.Task, artifact: str, folder: str) -> Checkpoint:
        archive = task.artifacts[artifact].get_local_copy(
            extract_archive=False,
            raise_on_error=True,
            force_download=True,
        )
        shutil.unpack_archive(archive, folder)
        return latest(FileCheckpoints(directory=folder), start_shapes, fresh)

    on_disk = latest(place.files, start_shapes, fresh)
    if on_disk is not fresh:
        return on_disk
    if place.artifact in place.task.artifacts:
        return unpacked(place.task, place.artifact, place.files.directory)
    match place.first_start:
        case FromScratch():
            return fresh
        case FromTask(task, artifact):
            with tempfile.TemporaryDirectory() as folder:
                return replace(fresh, state=unpacked(task, artifact, folder).state)


@overload
def latest(place: Checkpoints, start_shapes: Env, fresh: Checkpoint) -> Checkpoint:
    raise TypeError(f"no way to load from {type(place).__name__}")


@dispatch
def latest(place: Checkpoints, start_shapes: Env, fresh: Checkpoint) -> Checkpoint:
    raise TypeError(f"no way to load from {type(place).__name__}")
