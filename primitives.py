from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict
import numpy as np


@dataclass
class CommStats:
    rounds: int = 0
    bytes: float = 0.0
    per_op_rounds: Dict[str, int] = field(default_factory=dict)
    per_op_bytes: Dict[str, float] = field(default_factory=dict)

    def add(self, op: str, rounds: int = 0, bytes_sent: float = 0.0) -> None:
        if rounds:
            self.rounds += rounds
            self.per_op_rounds[op] = self.per_op_rounds.get(op, 0) + rounds
        if bytes_sent:
            self.bytes += bytes_sent
            self.per_op_bytes[op] = self.per_op_bytes.get(op, 0.0) + bytes_sent


def num_elems(x: np.ndarray) -> int:
    return int(np.size(x))


def ensure_2d_row_major(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return x.reshape(1, -1)
    return x


def to_fixed(x: np.ndarray, d: int) -> np.ndarray:
    # For simulation we keep floats; this helper is provided for completeness.
    return x


def from_fixed(x: np.ndarray, d: int) -> np.ndarray:
    return x


def prf(seed: bytes, counter: int, size: int) -> np.ndarray:
    # Deterministic pseudo-random values in [0,1) for stubbing
    rs = np.random.RandomState(abs(hash((seed, counter))) % (2**32))
    return rs.rand(size)

