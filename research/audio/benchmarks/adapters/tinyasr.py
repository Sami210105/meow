"""TinyASR adapter using the existing Rust runner protocol."""

from pathlib import Path

from ..schemas import DatasetItem, InferenceResult


class TinyASRAdapter:
    name = "tinyasr"

    def __init__(
        self,
        model_dir: Path,
        runtime_dir: Path,
        language: str = "hi,mr",
        threads: int = 1,
        paced: bool = True,
    ):
        self.model_dir, self.runtime_dir = model_dir, runtime_dir
        self.language, self.threads, self.paced = language, threads, paced
        self._runner = None

    def _load(self):
        from ..benchmark_tinyasr_legacy import create_runner

        self._runner, self._chunk_ms = create_runner(
            self.model_dir, self.language, self.threads, self.paced
        )

    def transcribe(self, item: DatasetItem) -> InferenceResult:
        import soundfile as sf

        if self._runner is None:
            self._load()
        self._runner.stdin.write(f"{item.audio_path}\n")
        self._runner.stdin.flush()
        response = self._runner.stdout.readline().rstrip("\n").split("\t", 3)
        if len(response) != 4 or response[0] == "ERROR":
            raise RuntimeError(
                f"TinyASR failed for {item.item_id}: {' '.join(response)}"
            )
        ttfo, decode_ms, flush_ms, text = response
        audio_ms = sf.info(item.audio_path).duration * 1000
        return InferenceResult(
            text=text,
            timing={
                "ttfo_ms": float(ttfo) if ttfo else None,
                "decode_ms": float(decode_ms),
                "flush_ms": float(flush_ms),
                "rtf_decode": round(float(decode_ms) / audio_ms, 4)
                if audio_ms
                else None,
            },
        )

    def close(self) -> None:
        if self._runner is not None:
            self._runner.stdin.close()
            self._runner.wait()
            self._runner = None
