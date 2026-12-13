"""Shared physical-unit, event and identity contract for the pilot."""
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Run:
    subject: int
    session: int
    paradigm: str
    data_uv: np.ndarray
    sfreq: float
    ch_names: list[str]
    events: np.ndarray
    source_path: str
    audit: dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.data_uv.shape[1] / self.sfreq

