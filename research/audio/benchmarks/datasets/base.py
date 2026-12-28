"""Shared filesystem dataset helpers."""

from pathlib import Path

from ..schemas import DatasetItem


def find_reference(audio_path: Path) -> Path | None:
    for candidate in (
        audio_path.with_name(f"{audio_path.stem}_ground_truth.txt"),
        audio_path.with_suffix(".txt"),
    ):
        if candidate.is_file():
            return candidate
    return None


def directory_items(root: Path) -> list[DatasetItem]:
    items = []
    for audio_path in sorted(root.glob("*.wav")):
        reference_path = find_reference(audio_path)
        if reference_path is None:
            raise ValueError(f"Missing ground truth for {audio_path.name}")
        items.append(
            DatasetItem(
                item_id=audio_path.stem,
                audio_path=audio_path,
                reference=reference_path.read_text(encoding="utf-8"),
                bucket=audio_path.stem.split("_")[0],
            )
        )
    if not items:
        raise ValueError(f"No .wav files found in {root}")
    return items
