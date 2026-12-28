"""Benchmark Gama's published NeMo file transcription API on the frozen corpus."""

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch

from . import runner_legacy as benchmark
from .stt_legacy import compute_error_rates, load_wav

MODEL_DIR = (
    Path(__file__).resolve().parents[3] / "artifacts" / "audio" / "models" / "gama"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--eval-dir", type=Path, default=benchmark.EVAL_DIR)
    parser.add_argument(
        "--lang", choices=("en", "hi", "mr", "ta", "ml", "auto"), default="auto"
    )
    parser.add_argument("--threads", type=int, default=min(os.cpu_count() or 1, 8))
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--runs", type=Path, default=benchmark.RUNS_DIR)
    args = parser.parse_args()

    clips = benchmark.load_clips(args.eval_dir)
    torch.set_num_threads(args.threads)
    sys.path.insert(0, str(args.model_dir.resolve()))
    from indic_stream import IndicStream

    model = IndicStream.from_pretrained(str(args.model_dir))
    rows = []
    for wav, gt_path in clips:
        print(f"running {wav.name} ...", file=sys.stderr)
        sample_rate, pcm = load_wav(wav)
        started = perf_counter()
        hypothesis = model.transcribe(str(wav), lang=args.lang).strip()
        elapsed_ms = (perf_counter() - started) * 1000
        audio_ms = len(pcm) * 1000 / sample_rate
        rows.append(
            {
                "clip": wav.name,
                "bucket": benchmark.bucket_of(wav),
                "hypothesis": hypothesis,
                "accuracy": compute_error_rates(
                    gt_path.read_text(encoding="utf-8"), hypothesis
                ),
                "audio_ms": round(audio_ms, 3),
                "offline_inference_ms": round(elapsed_ms, 3),
                "offline_rtf": round(elapsed_ms / audio_ms, 4) if audio_ms else None,
            }
        )

    agg = benchmark.aggregate(rows)
    total_audio_ms = sum(row["audio_ms"] for row in rows)
    total_inference_ms = sum(row["offline_inference_ms"] for row in rows)
    timing = {
        "total_audio_ms": round(total_audio_ms, 3),
        "total_inference_ms": round(total_inference_ms, 3),
        "mean_inference_ms": round(total_inference_ms / len(rows), 3),
        "offline_rtf": round(total_inference_ms / total_audio_ms, 4)
        if total_audio_ms
        else None,
    }
    print(f"Gama file transcription — {len(rows)} clips, lang={args.lang}")
    print(
        f"  {'clip':<22} {'bucket':<7} {'wer':>7} {'cer':>7} {'offline_rtf':>12} {'infer_ms':>10}"
    )
    for row in rows:
        acc = row["accuracy"]
        print(
            f"  {row['clip']:<22} {row['bucket']:<7} {acc['wer']:>6.1%} {acc['cer']:>7.1%} "
            f"{row['offline_rtf']:>12.3f} {row['offline_inference_ms']:>10.1f}"
        )
    print("\n  bucket     clips  ref_words     wer     cer")
    for bucket, stats in agg["buckets"].items():
        print(
            f"  {bucket:<10} {stats['clips']:>6} {stats['ref_words']:>10} "
            f"{stats['wer']:>6.1%} {stats['cer']:>7.1%}"
        )
    overall = agg["overall"]
    print(
        f"  {'OVERALL':<10} {overall['clips']:>6} {overall['ref_words']:>10} "
        f"{overall['wer']:>6.1%} {overall['cer']:>7.1%} (micro-averaged)"
    )
    print(
        f"  CPU offline throughput: RTF={timing['offline_rtf']:.3f}, "
        f"mean inference={timing['mean_inference_ms']:.0f} ms/clip"
    )

    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "model": "Thanushttk/gama",
        "model_files": {
            "checkpoint": str(args.model_dir / "indic-streaming-stt.nemo"),
            "checkpoint_sha256": sha256_file(
                args.model_dir / "indic-streaming-stt.nemo"
            ),
        },
        "provider": "cpu",
        "mode": "offline_file_transcription",
        "lang": args.lang,
        "threads": args.threads,
        "platform": platform.platform(),
        "python": sys.version,
        "runtime": {
            "nemo_toolkit": version("nemo_toolkit"),
            "megatron_core": version("megatron-core"),
            "torch": torch.__version__,
        },
        "corpus": str(args.eval_dir.resolve()),
        "corpus_sha256": benchmark.corpus_fingerprint(clips),
        "clips": rows,
        "aggregate": agg,
        "aggregate_timing": timing,
    }
    benchmark.save_run(args.runs, record)
    print(f"Archived run: {args.runs}", file=sys.stderr)
    if args.json:
        args.json.write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExiting...", file=sys.stderr)
        raise SystemExit(130)
