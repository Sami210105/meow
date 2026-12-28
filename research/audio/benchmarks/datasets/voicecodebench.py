"""Adapter for VoiceCodeBench-compatible WAV plus text directories."""

from pathlib import Path

from ..schemas import DatasetItem
from .base import directory_items


class VoiceCodeBenchDataset:
    name = "voicecodebench"

    def __init__(self, root: Path):
        self.root = root

    def items(self, limit: int | None = None) -> list[DatasetItem]:
        return directory_items(self.root)[:limit]
