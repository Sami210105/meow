"""Benchmark the streaming STT pipeline over a directory of wav + ground truth.

WHY: one clip can't show variance or which failure mode is worst. Clips are
grouped by bucket prefix (nat/pau/code/task/tail) so WER/CER and latency get
attributed to the condition each bucket was written to stress — a single
corpus-wide WER would hide "code-switching is fine, endpointing is broken".

Expected layout: artifacts/audio/datasets/personal-en/<clip>.wav next to <clip>_ground_truth.txt.
Run: uv run python -m experiments.audio.benchmark [--unpaced] [--json out.json]
"""

import argparse
import hashlib
import json
import platform
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

from .stt_legacy import add_model_args, compute_error_rates, create_recognizer, run

EVAL_DIR = (
    Path(__file__).resolve().parents[3]
    / "artifacts"
    / "audio"
    / "datasets"
    / "personal-en"
)
RUNS_DIR = Path(__file__).resolve().parents[3] / "artifacts" / "audio" / "runs"
GROUND_TRUTH_SUFFIX = "_ground_truth.txt"
BUCKETS = {"nat", "pau", "code", "task", "tail"}


def get_args():
    parser = argparse.ArgumentParser(
        description="Run the STT benchmark over a directory of wav + ground truth files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_model_args(parser)

    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=EVAL_DIR,
        help="Directory containing <clip>.wav files paired with <clip>_ground_truth.txt",
    )

    parser.add_argument(
        "--chunk-ms",
        type=int,
        default=100,
        help="Feed audio to the recognizer in chunks of this many milliseconds",
    )

    parser.add_argument(
        "--unpaced",
        action="store_true",
        help="Don't sleep between chunks; use this for a meaningful RTF (compute headroom)",
    )

    parser.add_argument(
        "--chunk-stats",
        action="store_true",
        help="Print one timing line per chunk to stderr",
    )

    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        metavar="PATH",
        help="Also write per-clip + aggregate results as JSON to PATH",
    )

    parser.add_argument(
        "--model-name",
        default=None,
        help="Stable label for this model in the run archive",
    )
    parser.add_argument(
        "--runs",
        type=Path,
        default=EVAL_DIR.parent / "runs.jsonl",
        help="Append one durable comparison record",
    )

    return parser.parse_args()


def find_ground_truth(wav: Path) -> Path | None:
    """Prefer the eval naming convention, fall back to a plain sidecar."""
    for candidate in (
        wav.with_name(f"{wav.stem}{GROUND_TRUTH_SUFFIX}"),
        wav.with_suffix(".txt"),
    ):
        if candidate.is_file():
            return candidate
    return None


def bucket_of(wav: Path) -> str:
    """nat_01.wav -> nat; the bucket names the failure mode the clip stresses."""
    return wav.stem.split("_")[0]


def micro(subset: list[dict]) -> dict:
    """Micro-average error rates (total errors / total refs, not mean of rates).

    WHY micro: a mean of per-clip percentages lets a 3-word clip weigh as much
    as a 45-word one and makes the corpus number lie.
    """
    ref_words = sum(r["accuracy"]["ref_words"] for r in subset)
    word_errs = sum(sum(r["accuracy"]["word_errors"].values()) for r in subset)
    ref_chars = sum(r["accuracy"]["ref_chars"] for r in subset)
    char_errs = sum(sum(r["accuracy"]["char_errors"].values()) for r in subset)
    return {
        "clips": len(subset),
        "ref_words": ref_words,
        "wer": round(word_errs / ref_words, 4) if ref_words else None,
        "ref_chars": ref_chars,
        "cer": round(char_errs / ref_chars, 4) if ref_chars else None,
    }


def aggregate(rows: list[dict]) -> dict:
    """Per-bucket and overall micro WER/CER."""
    buckets = sorted({r["bucket"] for r in rows})
    return {
        "overall": micro(rows),
        "buckets": {b: micro([r for r in rows if r["bucket"] == b]) for b in buckets},
    }


def _fmt(value, pct: bool = False) -> str:
    if value is None:
        return "n/a"
    if pct:
        return f"{value * 100:.1f}%"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def format_table(rows: list[dict], agg: dict, paced: bool) -> str:
    """Per-clip table + bucket/overall micro WER/CER for stdout."""
    lines = [
        f"STT benchmark — {agg['overall']['clips']} clips, paced={paced}",
        (
            f"  {'clip':<22} {'bucket':<7} {'wer':>7} {'cer':>7} {'words':>6} "
            f"{'ttfo_ms':>9} {'rtf':>6} {'flush_ms':>9} {'eou_ms':>8}"
        ),
    ]
    for r in rows:
        a = r["accuracy"]
        lines.append(
            f"  {r['clip']:<22} {r['bucket']:<7} "
            f"{_fmt(a['wer'], pct=True):>7} {_fmt(a['cer'], pct=True):>7} "
            f"{a['ref_words']:>6} {_fmt(r['ttfo_ms']):>9} {_fmt(r['rtf_decode']):>6} "
            f"{_fmt(r['flush_ms']):>9} {_fmt(r['end_of_audio_to_final_ms']):>8}"
        )

    lines.append("")
    lines.append(
        f"  {'bucket':<10} {'clips':>6} {'ref_words':>10} {'wer':>7} {'cer':>7}"
    )
    for b, s in agg["buckets"].items():
        lines.append(
            f"  {b:<10} {s['clips']:>6} {s['ref_words']:>10} "
            f"{_fmt(s['wer'], pct=True):>7} {_fmt(s['cer'], pct=True):>7}"
        )
    o = agg["overall"]
    lines.append(
        f"  {'OVERALL':<10} {o['clips']:>6} {o['ref_words']:>10} "
        f"{_fmt(o['wer'], pct=True):>7} {_fmt(o['cer'], pct=True):>7}  (micro-averaged)"
    )
    return "\n".join(lines)


def load_clips(eval_dir: Path) -> list[tuple[Path, Path]]:
    """Validate the corpus before any model work starts."""
    wavs = sorted(eval_dir.glob("*.wav"))
    if not wavs:
        raise ValueError(f"No .wav files found in {eval_dir}")

    missing_gt = [wav.name for wav in wavs if find_ground_truth(wav) is None]
    if missing_gt:
        raise ValueError(f"Missing ground truth for: {', '.join(missing_gt)}")

    invalid = [wav.name for wav in wavs if bucket_of(wav) not in BUCKETS]
    if invalid:
        raise ValueError(f"Invalid bucket prefix for: {', '.join(invalid)}")
    return [(wav, find_ground_truth(wav)) for wav in wavs]


def run_clips(
    clips: list[tuple[Path, Path]], args, recognizer, paced: bool
) -> list[dict]:
    rows: list[dict] = []
    for wav, gt_path in clips:
        print(f"running {wav.name} ...", file=sys.stderr)
        final_text, counters = run(
            recognizer,
            wav,
            chunk_ms=args.chunk_ms,
            paced=paced,
            chunk_stats=args.chunk_stats,
            render=False,
        )
        stats = counters.summary()
        rows.append(
            {
                "clip": wav.name,
                "bucket": bucket_of(wav),
                "hypothesis": final_text,
                "accuracy": compute_error_rates(
                    gt_path.read_text(encoding="utf-8"), final_text
                ),
                "ttfo_ms": stats["ttfo_ms"],
                "flush_ms": stats["flush_ms"],
                "flush_iters": stats["flush_iters"],
                "end_of_audio_to_final_ms": stats["end_of_audio_to_final_ms"],
                "rtf_decode": stats["rtf_decode"],
                "rtf_accept_decode": stats["rtf_accept_decode"],
            }
        )

    if not rows:
        raise ValueError("No clips with ground truth found.")
    return rows


def corpus_fingerprint(clips: list[tuple[Path, Path]]) -> str:
    digest = hashlib.sha256()
    for wav, reference in clips:
        digest.update(wav.name.encode())
        digest.update(wav.read_bytes())
        digest.update(reference.read_bytes())
    return digest.hexdigest()


def make_run_record(args, clips, rows, agg, paced: bool) -> dict:
    model_files = {
        name: str(getattr(args, name))
        for name in ("tokens", "encoder", "decoder", "joiner")
    }
    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "model": args.model_name or args.encoder.parent.name,
        "model_files": model_files,
        "provider": args.provider,
        "chunk_ms": args.chunk_ms,
        "paced": paced,
        "platform": platform.platform(),
        "python": sys.version,
        "corpus": str(args.eval_dir.resolve()),
        "corpus_sha256": corpus_fingerprint(clips),
        "clips": rows,
        "aggregate": agg,
    }


def save_run(path: Path, record: dict) -> None:
    from ..tools.migrate_runs import write_run

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    write_run(RUNS_DIR, run_id, record, "compatibility benchmark")


def main():
    args = get_args()
    try:
        clips = load_clips(args.eval_dir)
    except ValueError as error:
        print(error, file=sys.stderr)
        sys.exit(1)

    paced = not args.unpaced
    rows = run_clips(clips, args, create_recognizer(args), paced)
    agg = aggregate(rows)
    print(format_table(rows, agg, paced))
    save_run(args.runs, make_run_record(args, clips, rows, agg, paced))
    print(f"Archived run: {args.runs}", file=sys.stderr)

    if args.json is not None:
        args.json.write_text(
            json.dumps({"clips": rows, "aggregate": agg}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExiting...", file=sys.stderr)
        sys.exit(0)
