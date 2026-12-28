"""Adapter for the recorded personal evaluation corpus."""

from pathlib import Path

from ..schemas import DatasetItem
from .base import directory_items


class PersonalDataset:
    name = "personal"

    def __init__(self, root: Path):
        self.root = root

    def items(self, limit: int | None = None) -> list[DatasetItem]:
        return directory_items(self.root)[:limit]
