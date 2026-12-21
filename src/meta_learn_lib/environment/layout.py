from dataclasses import dataclass


@dataclass(frozen=True)
class Scanned:
    length: int
    level: int


@dataclass(frozen=True)
class Mapped:
    size: int
    level: int


type Axis = Scanned | Mapped


@dataclass(frozen=True)
class Layout:
    shape: tuple[int, ...]
    axes: tuple[Axis, ...]
    level: int


def extent(axis: Axis) -> int:
    match axis:
        case Scanned(length):
            return length
        case Mapped(size):
            return size
