"""Benchmark SraVaani's native streaming API on the frozen audio corpus."""

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter, sleep

import torch
from transformers import AutoModel

from . import runner_legacy as benchmark
from .stt_legacy import compute_error_rates, load_wav

MODEL_DIR = (
    Path(__file__).resolve().parents[3]
    / "artifacts"
    / "audio"
    / "models"
    / "sravaani-0.5-live"
)


def get_args():
    parser = argparse.ArgumentParser(
        description="Benchmark SraVaani's cache-aware streaming inference.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--eval-dir", type=Path, default=benchmark.EVAL_DIR)
    parser.add_argument("--chunk-ms", type=int, default=100)
    parser.add_argument(
        "--lookahead-ms", type=int, choices=(0, 80, 480, 1040), default=480
    )
    parser.add_argument("--threads", type=int, default=min(os.cpu_count() or 1, 8))
    parser.add_argument("--unpaced", action="store_true")
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--runs", type=Path, default=benchmark.RUNS_DIR)
    return parser.parse_args()


def run_clip(model, wav: Path, chunk_ms: int, paced: bool) -> tuple[str, dict]:
    sample_rate, pcm = load_wav(wav)
    step = max(1, int(sample_rate * chunk_ms / 1000))
    chunk_seconds = step / sample_rate
    stream = model.new_stream()
    started = perf_counter()
    deadline = started
    first_text = None
    last_audio = started
    stream_work_ms = 0.0

    for offset in range(0, len(pcm), step):
        if paced:
            delay = deadline - perf_counter()
            if delay > 0:
                sleep(delay)
            deadline += chunk_seconds

        chunk = pcm[offset : offset + step]
        before = perf_counter()
        partial = model.stream_audio(stream, chunk, sampling_rate=sample_rate)
        after = perf_counter()
        stream_work_ms += (after - before) * 1000
        last_audio = after
        if partial and first_text is None:
            first_text = after

    flush_start = perf_counter()
    final_text = model.finalize(stream).strip()
    final_at = perf_counter()
    audio_ms = len(pcm) * 1000 / sample_rate
    return final_text, {
        "ttfo_ms": round((first_text - started) * 1000, 3) if first_text else None,
        "flush_ms": round((final_at - flush_start) * 1000, 3),
        "flush_iters": 0,
        "end_of_audio_to_final_ms": round((final_at - last_audio) * 1000, 3),
        "rtf_decode": round(stream_work_ms / audio_ms, 4) if audio_ms else None,
        "rtf_accept_decode": round(stream_work_ms / audio_ms, 4) if audio_ms else None,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    args = get_args()
    clips = benchmark.load_clips(args.eval_dir)
    torch.set_num_threads(args.threads)
    model = (
        AutoModel.from_pretrained(args.model_dir, trust_remote_code=True)
        .to("cpu")
        .eval()
    )
    model.set_lookahead_ms(args.lookahead_ms)
    paced = not args.unpaced
    rows = []

    for wav, gt_path in clips:
        print(f"running {wav.name} ...", file=sys.stderr)
        hypothesis, timing = run_clip(model, wav, args.chunk_ms, paced)
        rows.append(
            {
                "clip": wav.name,
                "bucket": benchmark.bucket_of(wav),
                "hypothesis": hypothesis,
                "accuracy": compute_error_rates(
                    gt_path.read_text(encoding="utf-8"), hypothesis
                ),
                **timing,
            }
        )

    agg = benchmark.aggregate(rows)
    print(benchmark.format_table(rows, agg, paced))
    graph = args.model_dir / "model-asr-streaming.fp16.ts"
    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "model": "ARTPARK-IISc/SraVaani-0.5-live",
        "model_files": {"graph": str(graph), "graph_sha256": sha256_file(graph)},
        "provider": "cpu",
        "chunk_ms": args.chunk_ms,
        "lookahead_ms": model.config.lookahead_seconds * 1000,
        "paced": paced,
        "threads": args.threads,
        "platform": platform.platform(),
        "python": sys.version,
        "corpus": str(args.eval_dir.resolve()),
        "corpus_sha256": benchmark.corpus_fingerprint(clips),
        "timing_note": "RTF includes SraVaani stream_audio feature extraction and streaming decode.",
        "clips": rows,
        "aggregate": agg,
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
        sys.exit(130)
