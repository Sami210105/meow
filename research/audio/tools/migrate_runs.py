"""Normalize pre-refactor result files into canonical run directories."""

import json
import shutil
from pathlib import Path

FILES = (
    "config.json",
    "environment.json",
    "predictions.jsonl",
    "metrics.json",
    "buckets.json",
    "errors.jsonl",
    "run.log",
)


def write_run(root: Path, run_id: str, record: dict, source: str) -> None:
    run_dir = root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    clips = record.get("clips", [])
    predictions = [
        {
            "item_id": row.get("clip"),
            "bucket": row.get("bucket", "default"),
            "hypothesis": row.get("hypothesis", ""),
            "timing": {
                key: value
                for key, value in row.items()
                if key not in {"clip", "bucket", "hypothesis", "accuracy"}
            },
        }
        for row in clips
    ]
    metrics = [
        {
            "item_id": row.get("clip"),
            "bucket": row.get("bucket", "default"),
            **row.get("accuracy", {}),
        }
        for row in clips
    ]
    buckets = record.get("aggregate", {}).get("buckets", {})
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                key: value
                for key, value in record.items()
                if key not in {"clips", "aggregate"}
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "environment.json").write_text(
        json.dumps(
            {
                key: record[key]
                for key in ("timestamp", "platform", "python")
                if key in record
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as output:
        for row in predictions:
            output.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    (run_dir / "metrics.json").write_text(
        json.dumps(
            {"items": metrics, "aggregate": record.get("aggregate")},
            ensure_ascii=False,
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "buckets.json").write_text(
        json.dumps(buckets, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    (run_dir / "errors.jsonl").write_text("", encoding="utf-8")
    (run_dir / "run.log").write_text(
        f"Migrated from {source}; no new inference was performed.\n", encoding="utf-8"
    )


def migrate(root: Path) -> int:
    sources = []
    archive = root / "runs.jsonl"
    if archive.is_file():
        for index, line in enumerate(
            archive.read_text(encoding="utf-8").splitlines(), 1
        ):
            if line.strip():
                sources.append(
                    (f"historical-jsonl-{index:04d}", json.loads(line), str(archive))
                )
    for path in sorted(root.glob("*.json")):
        sources.append(
            (
                f"historical-{path.stem}",
                json.loads(path.read_text(encoding="utf-8")),
                str(path),
            )
        )
    coshe = root / "coshe"
    for path in sorted(coshe.glob("*.jsonl")) if coshe.is_dir() else []:
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        sources.append(
            (
                f"historical-coshe-{path.stem}",
                {"model": path.stem, "clips": rows},
                str(path),
            )
        )
    for run_id, record, source in sources:
        write_run(root, run_id, record, source)
    if sources:
        archive.unlink(missing_ok=True)
        for path in root.glob("*.json"):
            path.unlink()
        if coshe.is_dir():
            shutil.rmtree(coshe)
    return len(sources)


if __name__ == "__main__":
    print(f"Migrated {migrate(Path('artifacts/audio/runs'))} historical runs")
