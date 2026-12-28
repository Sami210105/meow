"""Nemotron streaming adapter backed by the existing sherpa-onnx path."""

from argparse import Namespace
from pathlib import Path

from ..schemas import DatasetItem, InferenceResult


class NemotronAdapter:
    name = "nemotron"

    def __init__(
        self,
        model_dir: Path,
        provider: str = "cpu",
        chunk_ms: int = 100,
        paced: bool = True,
    ):
        self.model_dir = model_dir
        self.provider = provider
        self.chunk_ms = chunk_ms
        self.paced = paced
        self._recognizer = None

    def _load(self):
        from .. import stt_legacy

        args = Namespace(
            tokens=self.model_dir / "tokens.txt",
            encoder=self.model_dir / "encoder.int8.onnx",
            decoder=self.model_dir / "decoder.int8.onnx",
            joiner=self.model_dir / "joiner.int8.onnx",
            provider=self.provider,
        )
        self._recognizer = stt_legacy.create_recognizer(args)

    def transcribe(self, item: DatasetItem) -> InferenceResult:
        from .. import stt_legacy

        if self._recognizer is None:
            self._load()
        text, counters = stt_legacy.run(
            self._recognizer, item.audio_path, self.chunk_ms, self.paced, render=False
        )
        return InferenceResult(text=text, timing=counters.summary())

    def close(self) -> None:
        self._recognizer = None
