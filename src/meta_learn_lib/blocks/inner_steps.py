from dataclasses import dataclass


@dataclass(frozen=True)
class Once: ...


@dataclass(frozen=True)
class Repeated:
    times: int


type InnerSteps = Once | Repeated
