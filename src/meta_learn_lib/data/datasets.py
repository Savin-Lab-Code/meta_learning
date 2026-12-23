import os
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import overload
import grain
import jax
import jax.numpy as jnp
import numpy as np
import torch
import torchvision
from PIL import Image
from plum import dispatch

from ..choices.cuts import Cut, cut
from ..choices.priors import Prior, draw_function, quantile_function
from ..lib_types import PRNG
from ..utility.util import fold_in


@dataclass(frozen=True)
class Pixels: ...


@dataclass(frozen=True)
class Normalize(Pixels):
    mean: tuple[float, ...]
    std: tuple[float, ...]


@dataclass(frozen=True)
class Binarize(Pixels):
    threshold: float


@dataclass(frozen=True)
class Raw(Pixels): ...


@dataclass(frozen=True)
class Region:
    x_low: float
    x_high: float
    y_low: float
    y_high: float


@dataclass(frozen=True)
class Centers: ...


@dataclass(frozen=True)
class Everywhere(Centers):
    count: int


@dataclass(frozen=True)
class Outside(Centers):
    region: Region
    count: int


@dataclass(frozen=True)
class Inside(Centers):
    region: Region
    count: int


@dataclass(frozen=True)
class OnGrid(Centers):
    region: Region
    per_axis: int


@dataclass(frozen=True)
class Dataset: ...


@dataclass(frozen=True)
class ImageFiles(Dataset):
    train: bool
    pixels: Pixels
    cut: Cut
    spurious_pixel: bool


@dataclass(frozen=True)
class Mnist(ImageFiles): ...


@dataclass(frozen=True)
class FashionMnist(ImageFiles): ...


@dataclass(frozen=True)
class Cifar10(ImageFiles): ...


@dataclass(frozen=True)
class Cifar100(ImageFiles): ...


@dataclass(frozen=True)
class ImageFolder(Dataset):
    directory: str
    height: int
    width: int
    pixels: Pixels
    cut: Cut


@dataclass(frozen=True)
class ArrayFiles(Dataset):
    files: tuple[str, ...]


@dataclass(frozen=True)
class PriorDraws(Dataset):
    prior: Prior
    shape: tuple[int, ...]
    count: int
    seed: int


@dataclass(frozen=True)
class Sos(Dataset):
    grid_size: int
    sigma_x: float
    sigma_y: float
    centers: Centers
    seed: int


@dataclass(frozen=True)
class NtmCopy(Dataset):
    min_length: int
    max_length: int
    bits_per_vector: int
    count: int
    mask_value: float
    seed: int


@dataclass(frozen=True)
class DelayAdd(Dataset):
    first_delay: int
    second_delay: int
    stretch: int
    bits: int
    count: int
    mask_value: float
    seed: int


@dataclass(frozen=True)
class Spacing: ...


@dataclass(frozen=True)
class Uniform(Spacing): ...


@dataclass(frozen=True)
class Quantile(Spacing):
    prior: Prior


@dataclass(frozen=True)
class Grid(Dataset):
    dimensions: int
    low: float
    high: float
    per_axis: int
    spacing: Spacing


@overload
def pixel_function(kind: Normalize) -> Callable[[torch.Tensor], torch.Tensor]:
    return torchvision.transforms.Normalize(kind.mean, kind.std)


@overload
def pixel_function(kind: Binarize) -> Callable[[torch.Tensor], torch.Tensor]:
    return lambda pixels: (pixels > kind.threshold).float()


@overload
def pixel_function(kind: Raw) -> Callable[[torch.Tensor], torch.Tensor]:
    return lambda pixels: pixels


@overload
def pixel_function(kind: Pixels) -> Callable[[torch.Tensor], torch.Tensor]:
    raise TypeError(f"no pixel function for {type(kind).__name__}")


@dispatch
def pixel_function(kind: Pixels) -> Callable[[torch.Tensor], torch.Tensor]:
    raise TypeError(f"no pixel function for {type(kind).__name__}")


@overload
def inverse_pixel_function(kind: Normalize) -> Callable[[np.ndarray], np.ndarray]:
    def undo(images: np.ndarray) -> np.ndarray:
        mean = np.asarray(kind.mean, dtype=images.dtype).reshape(-1, 1, 1)
        std = np.asarray(kind.std, dtype=images.dtype).reshape(-1, 1, 1)
        return images * std + mean

    return undo


@overload
def inverse_pixel_function(kind: Binarize) -> Callable[[np.ndarray], np.ndarray]:
    return lambda images: images


@overload
def inverse_pixel_function(kind: Raw) -> Callable[[np.ndarray], np.ndarray]:
    return lambda images: images


@overload
def inverse_pixel_function(kind: Pixels) -> Callable[[np.ndarray], np.ndarray]:
    raise TypeError(f"no inverse pixel function for {type(kind).__name__}")


@dispatch
def inverse_pixel_function(kind: Pixels) -> Callable[[np.ndarray], np.ndarray]:
    raise TypeError(f"no inverse pixel function for {type(kind).__name__}")


def with_spurious_pixel(example: tuple[Image.Image, int]) -> tuple[Image.Image, int]:
    image, label = example
    pixels = np.array(image)
    at = (label * 10) % pixels.shape[0]
    pixels[at, at] = 255
    return Image.fromarray(pixels), label


def inside(region: Region, points: np.ndarray) -> np.ndarray:
    across = (region.x_low <= points[:, 0]) & (points[:, 0] <= region.x_high)
    down = (region.y_low <= points[:, 1]) & (points[:, 1] <= region.y_high)
    return across & down


@overload
def center_points(kind: Everywhere, grid_size: int, rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(0.0, grid_size, (kind.count, 2))


@overload
def center_points(kind: Inside, grid_size: int, rng: np.random.Generator) -> np.ndarray:
    across = rng.uniform(kind.region.x_low, kind.region.x_high, kind.count)
    down = rng.uniform(kind.region.y_low, kind.region.y_high, kind.count)
    return np.stack([across, down], axis=1)


@overload
def center_points(kind: Outside, grid_size: int, rng: np.random.Generator) -> np.ndarray:
    kept = np.empty((0, 2))
    while len(kept) < kind.count:
        candidates = rng.uniform(0.0, grid_size, (2 * kind.count, 2))
        kept = np.concatenate([kept, candidates[~inside(kind.region, candidates)]])
    return kept[: kind.count]


@overload
def center_points(kind: OnGrid, grid_size: int, rng: np.random.Generator) -> np.ndarray:
    across = np.linspace(kind.region.x_low, kind.region.x_high, kind.per_axis)
    down = np.linspace(kind.region.y_low, kind.region.y_high, kind.per_axis)
    return np.stack(np.meshgrid(across, down, indexing="ij"), axis=-1).reshape(-1, 2)


@overload
def center_points(kind: Centers, grid_size: int, rng: np.random.Generator) -> np.ndarray:
    raise TypeError(f"no center points for {type(kind).__name__}")


@dispatch
def center_points(kind: Centers, grid_size: int, rng: np.random.Generator) -> np.ndarray:
    raise TypeError(f"no center points for {type(kind).__name__}")


def cross(grid_size: int, sigma_x: float, sigma_y: float, center: np.ndarray) -> np.ndarray:
    across, down = np.meshgrid(np.arange(grid_size), np.arange(grid_size), indexing="xy")
    center_x, center_y = center
    vertical = 0.5 * np.exp(-((across - center_x) ** 2) / (4 * sigma_x**2))
    horizontal = 0.5 * np.exp(-((down - center_y) ** 2) / (4 * sigma_y**2))
    return (vertical + horizontal)[None].astype(np.float32)


def generated(
    example: Callable[[PRNG], tuple[jax.Array, ...]],
    key: PRNG,
    count: int,
) -> grain.MapDataset[tuple[np.ndarray, ...]]:
    fields = tuple(np.asarray(field) for field in jax.vmap(example)(PRNG(jax.random.split(key, count))))
    return grain.MapDataset.range(count).map(lambda row: tuple(field[row] for field in fields))


@overload
def image_files(kind: Mnist, root: str) -> torchvision.datasets.VisionDataset:
    return torchvision.datasets.MNIST(root=root, train=kind.train, download=True)


@overload
def image_files(kind: FashionMnist, root: str) -> torchvision.datasets.VisionDataset:
    return torchvision.datasets.FashionMNIST(root=root, train=kind.train, download=True)


@overload
def image_files(kind: Cifar10, root: str) -> torchvision.datasets.VisionDataset:
    return torchvision.datasets.CIFAR10(root=root, train=kind.train, download=True)


@overload
def image_files(kind: Cifar100, root: str) -> torchvision.datasets.VisionDataset:
    return torchvision.datasets.CIFAR100(root=root, train=kind.train, download=True)


@overload
def image_files(kind: ImageFiles, root: str) -> torchvision.datasets.VisionDataset:
    raise TypeError(f"no image files for {type(kind).__name__}")


@dispatch
def image_files(kind: ImageFiles, root: str) -> torchvision.datasets.VisionDataset:
    raise TypeError(f"no image files for {type(kind).__name__}")


@overload
def load(kind: ImageFiles, root: str, global_seed: int) -> grain.MapDataset[tuple[np.ndarray, ...]]:
    examples = grain.MapDataset.source(image_files(kind, root))
    marked = examples.map(with_spurious_pixel) if kind.spurious_pixel else examples
    to_pixels = torchvision.transforms.Compose([torchvision.transforms.ToTensor(), pixel_function(kind.pixels)])
    return marked.map(lambda example: (cut(kind.cut, to_pixels(example[0]).numpy()), np.asarray(example[1])))


@overload
def load(kind: ImageFolder, root: str, global_seed: int) -> grain.MapDataset[tuple[np.ndarray, ...]]:
    to_pixels = torchvision.transforms.Compose(
        [
            torchvision.transforms.Resize(max(kind.height, kind.width)),
            torchvision.transforms.CenterCrop((kind.height, kind.width)),
            torchvision.transforms.ToTensor(),
            pixel_function(kind.pixels),
        ]
    )
    files = torchvision.datasets.ImageFolder(root=os.path.join(root, kind.directory), transform=to_pixels)
    examples = grain.MapDataset.source(files)
    return examples.map(lambda example: (cut(kind.cut, example[0].numpy()), np.asarray(example[1])))


@overload
def load(kind: ArrayFiles, root: str, global_seed: int) -> grain.MapDataset[tuple[np.ndarray, ...]]:
    arrays = [np.load(os.path.join(root, file), mmap_mode="r") for file in kind.files]
    return grain.MapDataset.range(len(arrays[0])).map(lambda row: tuple(np.asarray(array[row]) for array in arrays))


@overload
def load(kind: PriorDraws, root: str, global_seed: int) -> grain.MapDataset[tuple[np.ndarray, ...]]:
    key = PRNG(jax.random.key(fold_in(global_seed, zlib.crc32(b"prior draws"), kind.seed)))
    draws = np.asarray(draw_function(kind.prior)(key, (kind.count, *kind.shape)))
    return grain.MapDataset.range(kind.count).map(lambda row: (draws[row],))


@overload
def axis_values(kind: Uniform, evenly_spaced: np.ndarray) -> np.ndarray:
    return evenly_spaced


@overload
def axis_values(kind: Quantile, evenly_spaced: np.ndarray) -> np.ndarray:
    return np.asarray(quantile_function(kind.prior)(jnp.asarray(evenly_spaced)))


@overload
def axis_values(kind: Spacing, evenly_spaced: np.ndarray) -> np.ndarray:
    raise TypeError(f"no axis values for {type(kind).__name__}")


@dispatch
def axis_values(kind: Spacing, evenly_spaced: np.ndarray) -> np.ndarray:
    raise TypeError(f"no axis values for {type(kind).__name__}")


@overload
def load(kind: Grid, root: str, global_seed: int) -> grain.MapDataset[tuple[np.ndarray, ...]]:
    along_one_axis = axis_values(kind.spacing, np.linspace(kind.low, kind.high, kind.per_axis))
    every_axis = np.meshgrid(*([along_one_axis] * kind.dimensions), indexing="ij")
    points = np.stack(every_axis, axis=-1).reshape(-1, kind.dimensions).astype(np.float32)
    return grain.MapDataset.range(len(points)).map(lambda row: (points[row],))


@overload
def load(kind: Sos, root: str, global_seed: int) -> grain.MapDataset[tuple[np.ndarray, ...]]:
    rng = np.random.default_rng(fold_in(global_seed, zlib.crc32(b"sos"), kind.seed))
    centers = center_points(kind.centers, kind.grid_size, rng).astype(np.float32)
    examples = grain.MapDataset.range(len(centers))
    return examples.map(lambda row: (cross(kind.grid_size, kind.sigma_x, kind.sigma_y, centers[row]), centers[row]))


@overload
def load(kind: NtmCopy, root: str, global_seed: int) -> grain.MapDataset[tuple[np.ndarray, ...]]:
    def example(key: PRNG) -> tuple[jax.Array, jax.Array]:
        length_key, pattern_key = jax.random.split(key)
        length = jax.random.randint(length_key, (), kind.min_length, kind.max_length + 1)
        pattern = jax.random.bernoulli(pattern_key, 0.5, (kind.max_length, kind.bits_per_vector)).astype(jnp.float32)
        shown = jnp.concatenate([pattern, jnp.zeros((kind.max_length + 1, kind.bits_per_vector), jnp.float32)])
        step = jnp.arange(len(shown))
        reading = step < length
        marking = step == length
        writing = jnp.roll(reading, length + 1)
        recalled = jnp.roll(shown, length + 1, axis=0)
        bits_in = jnp.where(reading[:, None], shown, 0.0) + marking[:, None]
        end_channel = marking[:, None].astype(jnp.float32)
        inputs = jnp.concatenate([bits_in, end_channel], axis=1)
        targets = jnp.where(writing[:, None], recalled, kind.mask_value)
        return inputs, targets

    key = PRNG(jax.random.key(fold_in(global_seed, zlib.crc32(b"ntm copy"), kind.seed)))
    return generated(example, key, kind.count)


@overload
def load(kind: DelayAdd, root: str, global_seed: int) -> grain.MapDataset[tuple[np.ndarray, ...]]:
    def example(key: PRNG) -> tuple[jax.Array, jax.Array]:
        shown = jax.random.bernoulli(key, 0.5, (kind.bits,)).astype(jnp.float32)
        answer = 0.5 + 0.5 * jnp.roll(shown, kind.first_delay) - 0.25 * jnp.roll(shown, kind.second_delay)
        answerable = jnp.arange(kind.bits) >= max(kind.first_delay, kind.second_delay)
        inputs = jnp.stack([shown, 1 - shown], axis=1)
        targets = jnp.where(answerable[:, None], jnp.stack([answer, 1 - answer], axis=1), kind.mask_value)
        return jnp.repeat(inputs, kind.stretch, axis=0), jnp.repeat(targets, kind.stretch, axis=0)

    key = PRNG(jax.random.key(fold_in(global_seed, zlib.crc32(b"delay add"), kind.seed)))
    return generated(example, key, kind.count)


@overload
def load(kind: Dataset, root: str, global_seed: int) -> grain.MapDataset[tuple[np.ndarray, ...]]:
    raise TypeError(f"no loader for {type(kind).__name__}")


@dispatch
def load(kind: Dataset, root: str, global_seed: int) -> grain.MapDataset[tuple[np.ndarray, ...]]:
    raise TypeError(f"no loader for {type(kind).__name__}")
