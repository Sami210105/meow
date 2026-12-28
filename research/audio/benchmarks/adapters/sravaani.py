"""SraVaani streaming adapter retained for existing benchmark coverage."""

from pathlib import Path

from ..schemas import DatasetItem, InferenceResult


class SraVaaniAdapter:
    name = "sravaani"

    def __init__(
        self,
        model_dir: Path,
        lookahead_ms: int = 480,
        chunk_ms: int = 100,
        paced: bool = True,
    ):
        self.model_dir, self.lookahead_ms, self.chunk_ms, self.paced = (
            model_dir,
            lookahead_ms,
            chunk_ms,
            paced,
        )
        self._model = None

    def _load(self):
        import torch
        from transformers import AutoModel

        torch.set_num_threads(1)
        self._model = (
            AutoModel.from_pretrained(self.model_dir, trust_remote_code=True)
            .to("cpu")
            .eval()
        )
        self._model.set_lookahead_ms(self.lookahead_ms)

    def transcribe(self, item: DatasetItem) -> InferenceResult:
        from ..benchmark_sravaani_legacy import run_clip

        if self._model is None:
            self._load()
        text, timing = run_clip(self._model, item.audio_path, self.chunk_ms, self.paced)
        return InferenceResult(text=text, timing=timing)

    def close(self) -> None:
        self._model = None
