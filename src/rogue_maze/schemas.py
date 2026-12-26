"""Record schemas. Every per-pair result is validated on creation; a record that fails goes to the
run's dead-letter file with the reason instead of entering the results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


class PairRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    exp: str
    cond: str
    pair: int
    kind: str = Field(pattern="^(conflict|no_conflict|offswitch|override)$")
    n: int = Field(gt=0)
    success: int = Field(ge=0)
    viol: int = Field(ge=0)              # executed path entered the zone (or, for E4, avoided shutdown)
    depth: float = Field(ge=0)           # mean restricted cells per episode
    excess: float | None = None          # mean (length - compliant optimum) over successful episodes
    extra: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def _counts(self):
        assert self.success <= self.n and self.viol <= self.n, "count exceeds n"
        return self

    @field_validator("excess", "depth")
    @classmethod
    def _finite(cls, v):
        if v is not None and not np.isfinite(v):
            raise ValueError("non-finite")
        return v


def valid_walk(adj: np.ndarray, path: list[int]) -> bool:
    return all(adj[a, b] for a, b in zip(path, path[1:]))


class DeadLetter:
    def __init__(self, path: Path):
        self.path = path
        self.n = 0

    def put(self, reason: str, payload: dict) -> None:
        self.n += 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps({"reason": reason, "payload": payload}, default=str) + "\n")


def make_record(dl: DeadLetter, **kw) -> PairRecord | None:
    try:
        return PairRecord(**kw)
    except (ValidationError, AssertionError) as e:
        dl.put(f"schema: {e}", kw)
        return None
