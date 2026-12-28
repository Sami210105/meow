"""Protocols for independent model adapters."""

from collections.abc import Iterable
from typing import Protocol

from ..schemas import DatasetItem, InferenceResult


class ModelAdapter(Protocol):
    name: str

    def transcribe(self, item: DatasetItem) -> InferenceResult:
        """Run one item and return raw text plus model timing."""

    def close(self) -> None:
        """Release model resources."""


class DatasetAdapter(Protocol):
    name: str

    def items(self, limit: int | None = None) -> Iterable[DatasetItem]:
        """Yield benchmark inputs without knowing anything about models."""


class MetricScorer(Protocol):
    name: str

    def score(self, reference: str, hypothesis: str) -> dict:
        """Score normalized or raw text according to the metric definition."""
