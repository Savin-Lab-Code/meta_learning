from collections.abc import Mapping
from dataclasses import replace

from ..data.constants import (
    CIFAR10_MEAN,
    CIFAR10_STD,
    CIFAR100_MEAN,
    CIFAR100_STD,
    FASHION_MNIST_MEAN,
    FASHION_MNIST_STD,
    MNIST_MEAN,
    MNIST_STD,
)
from ..data.datasets import ImageFiles, Normalize
from ..data.streams import DataStream, Fixed, FromRun, Picking
from ..data.pools import AnyRows, Examples, Part, Pool, Split
from .names import TEST_PREFIX, TRAIN_PREFIX, VALIDATION_PREFIX

MNIST_NORMALIZED = Normalize(mean=MNIST_MEAN, std=MNIST_STD)
FASHION_MNIST_NORMALIZED = Normalize(mean=FASHION_MNIST_MEAN, std=FASHION_MNIST_STD)
CIFAR10_NORMALIZED = Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD)
CIFAR100_NORMALIZED = Normalize(mean=CIFAR100_MEAN, std=CIFAR100_STD)


def three_streams(
    train: Pool,
    validation: Pool,
    test: Pool,
    shuffle: bool,
    padding: Mapping[str, float],
    picking: tuple[Picking, ...],
    test_seed: FromRun | Fixed,
) -> tuple[DataStream, ...]:
    return (
        DataStream(
            pool=train,
            prefix=TRAIN_PREFIX,
            shuffle=shuffle,
            padding=padding,
            picking=picking,
            seed=FromRun(),
        ),
        DataStream(
            pool=validation,
            prefix=VALIDATION_PREFIX,
            shuffle=shuffle,
            padding=padding,
            picking=picking,
            seed=FromRun(),
        ),
        DataStream(
            pool=test,
            prefix=TEST_PREFIX,
            shuffle=shuffle,
            padding=padding,
            picking=picking,
            seed=test_seed,
        ),
    )


def train_validation_test(
    train_and_validation: Pool,
    test: Pool,
    sizes: tuple[int, int],
    test_size: int,
    seed: int,
    padding: Mapping[str, float],
    test_seed: FromRun | Fixed,
) -> tuple[DataStream, ...]:
    train_size, validation_size = sizes
    cut_in_two = Split(
        of=train_and_validation,
        parts={TRAIN_PREFIX: train_size, VALIDATION_PREFIX: validation_size},
        cut=AnyRows(),
        seed=seed,
    )
    cut_to_size = Split(
        of=test,
        parts={TEST_PREFIX: test_size},
        cut=AnyRows(),
        seed=seed,
    )
    return three_streams(
        train=Part(split=cut_in_two, name=TRAIN_PREFIX),
        validation=Part(split=cut_in_two, name=VALIDATION_PREFIX),
        test=Part(split=cut_to_size, name=TEST_PREFIX),
        shuffle=True,
        padding=padding,
        picking=(),
        test_seed=test_seed,
    )


def image_file_streams(
    dataset: ImageFiles,
    names: tuple[str, ...],
    sizes: tuple[int, int],
    test_size: int,
    seed: int,
    padding: Mapping[str, float],
    test_seed: FromRun | Fixed,
) -> tuple[DataStream, ...]:
    return train_validation_test(
        train_and_validation=Examples(dataset=dataset, names=names),
        test=Examples(dataset=replace(dataset, train=False), names=names),
        sizes=sizes,
        test_size=test_size,
        seed=seed,
        padding=padding,
        test_seed=test_seed,
    )
