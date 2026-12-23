"""User-controlled inference settings. Tasks have no dependency on the transport."""

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any


def setting(name: str, default: str | None = None) -> str | None:
    """Use the old environment prefix only when the new value is unset."""
    return os.getenv(f"STREAMSGL_{name}") or os.getenv(f"PRELUDE_{name}") or default


def _text(text, times):
    return text


def _label(index, ts):
    return f"\n[Frame {index} at {ts:.3f}s]\n"


@dataclass(frozen=True)
class Task:
    prompt: str | Callable[[Sequence[float]], str] = (
        "Describe the changes across these frames."
    )
    system: str = "You are a helpful assistant."
    label: Callable[[int, float], str] = _label
    parse: Callable[[str, Sequence[float]], Any] = _text


@dataclass(frozen=True)
class SamplingParams:
    max_new_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0

    def __post_init__(self):
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 1:
            raise ValueError("expected a positive token budget")
        if not 0 <= self.temperature < float("inf") or not 0 < self.top_p <= 1:
            raise ValueError("invalid temperature or top_p")
