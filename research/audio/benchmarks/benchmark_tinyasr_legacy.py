"""Run TinyASR streaming inference over the recorded personal corpus."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import soundfile as sf
import torch
from tqdm import tqdm

from . import runner_legacy as benchmark
from .stt_legacy import compute_error_rates

MODEL_DIR = (
    Path(__file__).resolve().parents[3] / "artifacts" / "audio" / "models" / "tinyasr"
)
RUNNER_DIR = Path(__file__).resolve().parents[2] / "runtimes" / "tinyasr"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def create_runner(model_dir: Path, language: str, threads: int, paced: bool):
    pack = "hi-mr-ur.tzf" if language != "en" else "en-ru-uk.tzf"
    asr = model_dir / pack
    vad = model_dir / "silero_vad.onnx"
    missing = [path for path in (asr, vad) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing TinyASR model files: {', '.join(map(str, missing))}"
        )
    executable = RUNNER_DIR / "target" / "release" / "tinyasr_runner"
    if not executable.is_file():
        build = subprocess.run(
            [
                "cargo",
                "build",
                "--release",
                "--manifest-path",
                str(RUNNER_DIR / "Cargo.toml"),
            ],
            check=False,
            text=True,
            capture_output=True,
        )
        if build.returncode:
            raise RuntimeError(f"TinyASR native build failed:\n{build.stderr}")
    args = [str(executable), str(asr), str(vad), str(threads)]
    args.append(language)
    if paced:
        args.append("paced")
    runner = subprocess.Popen(
        args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
    )
    ready = runner.stdout.readline().strip().split("\t")
    if len(ready) != 2 or ready[0] != "READY":
        runner.terminate()
        raise RuntimeError(f"TinyASR runner failed to initialize: {' '.join(ready)}")
    return runner, int(ready[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, default=benchmark.EVAL_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument(
        "--language", choices=("en", "hi", "mr", "ur", "hi,mr"), default="hi,mr"
    )
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument(
        "--unpaced",
        action="store_true",
        help="Measure compute headroom without real-time pacing",
    )
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--runs", type=Path, default=benchmark.RUNS_DIR)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")

    clips = benchmark.load_clips(args.eval_dir)
    torch.set_num_threads(args.threads)
    paced = not args.unpaced
    started = perf_counter()
    runner, chunk_ms = create_runner(args.model_dir, args.language, args.threads, paced)
    model_load_ms = round((perf_counter() - started) * 1000, 3)
    rows = []
    try:
        for wav, gt_path in tqdm(
            clips,
            desc=f"tinyasr-{args.language}",
            unit="clip",
            file=sys.stderr,
            dynamic_ncols=True,
        ):
            info = sf.info(wav)
            if (info.samplerate, info.channels, info.subtype) != (16000, 1, "PCM_16"):
                raise ValueError(f"TinyASR expects mono 16 kHz PCM16: {wav}")
            runner.stdin.write(f"{wav}\n")
            runner.stdin.flush()
            response = runner.stdout.readline().rstrip("\n").split("\t", 3)
            if len(response) != 4 or response[0] == "ERROR":
                raise RuntimeError(
                    f"TinyASR failed for {wav.name}: {' '.join(response)}"
                )
            ttfo, decode_ms, flush_ms, hypothesis = response
            audio_ms = info.duration * 1000
            decode_ms, flush_ms = float(decode_ms), float(flush_ms)
            rows.append(
                {
                    "clip": wav.name,
                    "bucket": benchmark.bucket_of(wav),
                    "hypothesis": hypothesis,
                    "accuracy": compute_error_rates(
                        gt_path.read_text(encoding="utf-8"), hypothesis
                    ),
                    "ttfo_ms": float(ttfo) if ttfo else None,
                    "flush_ms": round(flush_ms, 3),
                    "flush_iters": 0,
                    "end_of_audio_to_final_ms": round(flush_ms, 3),
                    "rtf_decode": round(decode_ms / audio_ms, 4) if audio_ms else None,
                    "rtf_accept_decode": round(decode_ms / audio_ms, 4)
                    if audio_ms
                    else None,
                }
            )
    finally:
        runner.stdin.close()
        runner.wait()

    aggregate = benchmark.aggregate(rows)
    print(benchmark.format_table(rows, aggregate, paced))
    pack = "hi-mr-ur.tzf" if args.language != "en" else "en-ru-uk.tzf"
    model_files = {
        str(path): sha256(path)
        for path in (args.model_dir / pack, args.model_dir / "silero_vad.onnx")
    }
    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "model": f"TelegramMessenger/TinyASR ({args.language})",
        "model_files": model_files,
        "provider": "cpu",
        "threads": args.threads,
        "chunk_ms": chunk_ms,
        "paced": paced,
        "platform": platform.platform(),
        "python": sys.version,
        "corpus": str(args.eval_dir.resolve()),
        "corpus_sha256": benchmark.corpus_fingerprint(clips),
        "model_load_ms": model_load_ms,
        "timing_note": "RTF sums TinyASR streaming push time; TTFO includes pacing when enabled.",
        "clips": rows,
        "aggregate": aggregate,
    }
    benchmark.save_run(args.runs, record)
    print(f"Archived run: {args.runs}", file=sys.stderr)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
