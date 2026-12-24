from dataclasses import dataclass


@dataclass(frozen=True)
class SummedInside: ...


@dataclass(frozen=True)
class SummedAfter: ...


type SharedGradient = SummedInside | SummedAfter
