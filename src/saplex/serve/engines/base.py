"""The engine interface: what the serving stack asks of a model, one frame per step (docs/spec/07-serving.md)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


class Engine(Protocol):
    name: str  # shown on the page with its revision
    frame_samples: int  # 1920 (12.5 Hz) or 3200 (7.5 Hz)

    def open(self) -> None: ...  # load weights, compile, warm up
    def start(self, seed: int) -> None: ...  # new conversation: reset every state
    def step(self, pcm: np.ndarray) -> StepOut: ...  # float32 [frame_samples] in
    def close(self) -> None: ...


@dataclass
class StepOut:
    pcm: np.ndarray  # float32 [frame_samples], agent audio of this step
    token: int | None  # fed token for display (None for engines without one)
    kind: str  # content | pause | ss | se | pend | none
