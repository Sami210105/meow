"""Unified benchmark lifecycle and canonical artifact writer."""

import json
import platform
import sys
import uuid
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from .metrics.registry import get_scorers
from .schemas import RunConfig


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


class BenchmarkRunner:
    def __init__(self, output_root: Path, model, dataset, config: RunConfig):
        self.output_root = output_root
        self.model = model
        self.dataset = dataset
        self.config = config

    def run(self, limit: int | None = None, run_id: str | None = None) -> Path:
        run_id = (
            run_id
            or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
        )
        run_dir = self.output_root / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        _write_json(
            run_dir / "config.json",
            {
                "model": self.config.model,
                "dataset": self.config.dataset,
                "metrics": self.config.metrics,
                "options": self.config.options,
            },
        )
        _write_json(
            run_dir / "environment.json",
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "python": sys.version,
                "platform": platform.platform(),
            },
        )
        predictions = run_dir / "predictions.jsonl"
        errors = run_dir / "errors.jsonl"
        bucket_metrics = defaultdict(list)
        all_metrics = []
        scorers = get_scorers(self.config.metrics)
        try:
            with (
                predictions.open("w", encoding="utf-8") as prediction_file,
                errors.open("w", encoding="utf-8") as error_file,
                (run_dir / "run.log").open("w", encoding="utf-8") as log_file,
            ):
                for item in self.dataset.items(limit):
                    started = perf_counter()
                    try:
                        result = self.model.transcribe(item)
                        elapsed_ms = round((perf_counter() - started) * 1000, 3)
                        row = {
                            "item_id": item.item_id,
                            "bucket": item.bucket,
                            "hypothesis": result.text,
                            "timing": {"wall_ms": elapsed_ms, **result.timing},
                            "metadata": result.metadata,
                        }
                        prediction_file.write(
                            json.dumps(row, ensure_ascii=False) + "\n"
                        )
                        scores = {
                            scorer.name: scorer.score(item.reference or "", result.text)
                            for scorer in scorers
                        }
                        metric_row = {
                            "item_id": item.item_id,
                            "bucket": item.bucket,
                            **scores,
                        }
                        all_metrics.append(metric_row)
                        bucket_metrics[item.bucket].append(metric_row)
                        log_file.write(f"{item.item_id}\tok\n")
                    except Exception as exc:  # noqa: BLE001 - isolate one failed item
                        error_file.write(
                            json.dumps(
                                {
                                    "item_id": item.item_id,
                                    "error": type(exc).__name__,
                                    "message": str(exc),
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        log_file.write(f"{item.item_id}\terror\t{type(exc).__name__}\n")
        finally:
            self.model.close()
        _write_json(run_dir / "metrics.json", {"items": all_metrics})
        _write_json(
            run_dir / "buckets.json",
            {bucket: rows for bucket, rows in sorted(bucket_metrics.items())},
        )
        return run_dir
