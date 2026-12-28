"""CoSHE dataset adapter backed by the existing SSD-safe preparation code."""

from pathlib import Path

from ..schemas import DatasetItem


class CoSHEDataset:
    name = "coshe"

    def __init__(self, root: Path):
        self.root = root

    def items(self, limit: int | None = None) -> list[DatasetItem]:
        from ..benchmark_coshe_legacy import prepare_dataset

        rows, revision = prepare_dataset(self.root)
        items = [
            DatasetItem(
                item_id=str(row["id"]),
                audio_path=self.root / "audio" / row["clip"],
                reference=row.get("reference", ""),
                bucket=row.get("bucket", "default"),
                metadata={"dataset_revision": revision, **row},
            )
            for row in rows
        ]
        return items[:limit]
