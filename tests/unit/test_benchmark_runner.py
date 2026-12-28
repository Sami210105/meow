import json
from pathlib import Path

from research.audio.benchmarks.runner import BenchmarkRunner
from research.audio.benchmarks.schemas import DatasetItem, InferenceResult, RunConfig


class FakeModel:
    def transcribe(self, item: DatasetItem) -> InferenceResult:
        if item.item_id == "bad":
            raise RuntimeError("synthetic failure")
        return InferenceResult(text=item.reference or "", timing={"model_ms": 1})

    def close(self) -> None:
        pass


class FakeDataset:
    def items(self, limit=None):
        items = [
            DatasetItem("good", Path("good.wav"), "hello world", "speech"),
            DatasetItem("bad", Path("bad.wav"), "hello", "speech"),
        ]
        return items[:limit]


def test_runner_writes_canonical_artifacts(tmp_path):
    run_dir = BenchmarkRunner(
        tmp_path,
        FakeModel(),
        FakeDataset(),
        RunConfig("fake", "fake", ("wer", "cer")),
    ).run(run_id="test-run")

    assert {path.name for path in run_dir.iterdir()} == {
        "config.json",
        "environment.json",
        "predictions.jsonl",
        "metrics.json",
        "buckets.json",
        "errors.jsonl",
        "run.log",
    }
    assert len(run_dir.joinpath("predictions.jsonl").read_text().splitlines()) == 1
    error = json.loads(run_dir.joinpath("errors.jsonl").read_text().splitlines()[0])
    assert error["item_id"] == "bad"
