from dataclasses import dataclass


@dataclass(frozen=True)
class Always: ...


@dataclass(frozen=True)
class Flagged:
    name: str


type ResetSchedule = Always | Flagged
