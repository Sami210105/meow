"""Small, stable data contracts shared by benchmark adapters."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DatasetItem:
    item_id: str
    audio_path: Path
    reference: str | None = None
    bucket: str = "default"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InferenceResult:
    text: str
    timing: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RunConfig:
    model: str
    dataset: str
    metrics: tuple[str, ...] = ("wer", "cer")
    options: dict[str, Any] = field(default_factory=dict)
