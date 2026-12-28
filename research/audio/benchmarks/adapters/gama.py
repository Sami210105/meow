"""Gama adapter shell; model-specific loading remains lazy."""

from pathlib import Path
from time import perf_counter

from ..schemas import DatasetItem, InferenceResult


class GamaAdapter:
    name = "gama"

    def __init__(self, model_dir: Path, language: str = "auto"):
        self.model_dir = model_dir
        self.language = language
        self._model = None

    def _load(self):
        import sys

        sys.path.insert(0, str(self.model_dir.resolve()))
        from indic_stream import IndicStream

        self._model = IndicStream.from_pretrained(str(self.model_dir))

    def transcribe(self, item: DatasetItem) -> InferenceResult:
        from .. import stt_legacy

        if self._model is None:
            self._load()
        sample_rate, pcm = stt_legacy.load_wav(item.audio_path)
        started = perf_counter()
        text = self._model.transcribe(str(item.audio_path), lang=self.language).strip()
        elapsed_ms = (perf_counter() - started) * 1000
        audio_ms = len(pcm) * 1000 / sample_rate
        return InferenceResult(
            text=text,
            timing={
                "offline_inference_ms": round(elapsed_ms, 3),
                "offline_rtf": round(elapsed_ms / audio_ms, 4) if audio_ms else None,
            },
        )

    def close(self) -> None:
        self._model = None
