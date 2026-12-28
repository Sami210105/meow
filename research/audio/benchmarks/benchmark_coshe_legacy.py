"""Stream CoSHE-Eval to the attached SSD and compare ASR backends."""

import argparse
import atexit
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from time import perf_counter

import soundfile as sf
import soxr
import torch
from tqdm import tqdm

from . import runner_legacy as benchmark
from . import stt_legacy as stt

DATASET = "soketlabs/CoSHE-Eval"
DEFAULT_ROOT = Path("/run/media/ojas/PortableSSD/meow-benchmarks/CoSHE-Eval")
EXPECTED_ROWS = 1985
SAMPLE_RATE = 16000
CHUNK_MS = 100
LOOKAHEAD_MS = 480
MODEL_NAMES = (
    "sravaani-0.5-live",
    "sravaani-1.0-live",
    "nemotron-multilingual",
    "gama",
    "cohere-nano-hinglish-marathi",
    "tinyasr-hi-mr",
    "zipformer-hindi-hinglish",
)
MODEL_ROOT = Path(__file__).resolve().parents[3] / "artifacts" / "audio" / "models"
SRA05 = MODEL_ROOT / "sravaani-0.5-live"
NEMOTRON = MODEL_ROOT / "nemotron-3.5-asr-streaming-en-0.6b-560ms-int8"
GAMA = MODEL_ROOT / "gama"
COHERE = Path(
    "/run/media/ojas/PortableSSD/meow-benchmarks/models/cohere-transcribe-2-nano-hinglish-marathi"
)
TINYASR = Path("/run/media/ojas/PortableSSD/meow-benchmarks/models/TinyASR/models")
ZIPFORMER = Path(
    "/run/media/ojas/PortableSSD/meow-benchmarks/models/hindi-hinglish-zipformer-ctc-streaming"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(root: Path) -> list[dict]:
    path = root / "manifest.jsonl"
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def prepare_dataset(root: Path) -> tuple[list[dict], str]:
    if root == DEFAULT_ROOT and not root.parents[1].is_mount():
        raise RuntimeError(
            f"External SSD is not mounted at {root.parents[1]}; refusing to write the dataset locally."
        )
    root.mkdir(parents=True, exist_ok=True)
    audio_dir = root / "audio"
    audio_dir.mkdir(exist_ok=True)
    cache = root / "cache"
    os.environ["HF_HOME"] = str(cache)
    os.environ["HF_DATASETS_CACHE"] = str(cache / "datasets")

    from datasets import Audio, load_dataset
    from huggingface_hub import HfApi

    manifest_path = root / "manifest.jsonl"
    metadata_path = root / "dataset.json"
    existing = load_manifest(root) if manifest_path.exists() else []
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        revision = metadata["revision"]
        if metadata.get("complete") and len(existing) == EXPECTED_ROWS:
            if all((audio_dir / row["clip"]).is_file() for row in existing):
                return existing, revision
            raise ValueError(
                "SSD dataset manifest is complete but audio is missing; restore the files or move the cache aside."
            )
        current_revision = HfApi().dataset_info(DATASET).sha
        if current_revision != revision:
            raise ValueError(
                "SSD dataset cache has a different CoSHE-Eval revision; move it aside before refreshing."
            )
    else:
        revision = HfApi().dataset_info(DATASET).sha
        metadata = {
            "dataset": DATASET,
            "split": "eval",
            "revision": revision,
            "complete": False,
        }
        metadata_path.write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )

    known = {row["clip"] for row in existing}
    stream = load_dataset(DATASET, split="eval", streaming=True, revision=revision)
    stream = stream.cast_column("audio", Audio(decode=False))
    with manifest_path.open("a", encoding="utf-8") as manifest:
        for index, row in enumerate(stream, start=1):
            clip = Path(row["audio_file_name"]).name
            if clip != row["audio_file_name"] or not clip.lower().endswith(".wav"):
                raise ValueError(
                    f"Unsafe or unexpected audio filename: {row['audio_file_name']!r}"
                )
            target = audio_dir / clip
            if clip not in known or not target.is_file():
                payload = row["audio"].get("bytes")
                if payload is None:
                    raise ValueError(f"Streaming row has no WAV bytes: {clip}")
                temporary = target.with_suffix(".wav.part")
                temporary.write_bytes(payload)
                temporary.replace(target)
                item = {
                    "clip": clip,
                    "reference": row["transcription"],
                    "source_sha256": hashlib.sha256(payload).hexdigest(),
                    "audio_seconds": round(sf.info(target).duration, 6),
                }
                manifest.write(json.dumps(item, ensure_ascii=False) + "\n")
                manifest.flush()
                existing.append(item)
                known.add(clip)
            if index % 100 == 0:
                print(f"streamed {index}/{EXPECTED_ROWS} dataset rows", file=sys.stderr)

    if len(existing) != EXPECTED_ROWS:
        raise ValueError(
            f"CoSHE-Eval revision {revision} yielded {len(existing)} rows; expected {EXPECTED_ROWS}"
        )
    metadata.update({"rows": len(existing), "complete": True})
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return existing, revision


def model_files(name: str, root: Path) -> list[Path]:
    if name == "sravaani-0.5-live":
        return [SRA05 / "model-asr-streaming.fp16.ts"]
    if name == "sravaani-1.0-live":
        return [
            root.parent / "models" / "sravaani-1.0-live" / "model-asr-streaming.fp16.ts"
        ]
    if name == "nemotron-multilingual":
        return [
            NEMOTRON / file
            for file in (
                "tokens.txt",
                "encoder.int8.onnx",
                "decoder.int8.onnx",
                "joiner.int8.onnx",
            )
        ]
    if name == "gama":
        return [GAMA / "indic-streaming-stt.nemo"]
    if name == "cohere-nano-hinglish-marathi":
        return sorted(COHERE.glob("*.safetensors"))
    if name == "tinyasr-hi-mr":
        return [TINYASR / "hi-mr-ur.tzf", TINYASR / "silero_vad.onnx"]
    return [ZIPFORMER / "model_p3_epoch15_avg8.pt", ZIPFORMER / "tokens.txt"]


def make_backend(name: str, root: Path):
    if name == "cohere-nano-hinglish-marathi":
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        processor = AutoProcessor.from_pretrained(COHERE, local_files_only=True)
        model = (
            AutoModelForSpeechSeq2Seq.from_pretrained(
                COHERE,
                local_files_only=True,
                dtype=torch.float32,
            )
            .to("cpu")
            .eval()
        )

        def transcribe(path):
            audio, rate = sf.read(path, dtype="float32")
            if rate != SAMPLE_RATE:
                raise ValueError(f"expected {SAMPLE_RATE} Hz audio, got {rate}")
            pieces = []
            chunk = SAMPLE_RATE * 30
            for start in range(0, len(audio), chunk):
                segment = audio[start : start + chunk]
                inputs = processor.apply_transcription_request(segment, language="en")
                with torch.inference_mode():
                    output = model.generate(
                        **inputs,
                        max_new_tokens=max(
                            200, int(len(segment) / SAMPLE_RATE * 10) + 32
                        ),
                    )
                pieces.append(processor.decode(output[0], skip_special_tokens=True))
            return " ".join(pieces), None

        return transcribe

    if name == "tinyasr-hi-mr":
        project = Path(__file__).resolve().parents[2] / "runtimes" / "tinyasr"
        executable = project / "target" / "release" / "tinyasr_runner"
        if not executable.is_file():
            build = subprocess.run(
                [
                    "cargo",
                    "build",
                    "--release",
                    "--manifest-path",
                    str(project / "Cargo.toml"),
                ],
                check=False,
                text=True,
                capture_output=True,
            )
            if build.returncode:
                raise RuntimeError(f"TinyASR native build failed:\n{build.stderr}")
        runner = subprocess.Popen(
            [
                str(executable),
                str(TINYASR / "hi-mr-ur.tzf"),
                str(TINYASR / "silero_vad.onnx"),
                str(torch.get_num_threads()),
                "hi,mr",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        ready = runner.stdout.readline().strip().split("\t")
        if len(ready) != 2 or ready[0] != "READY":
            runner.terminate()
            raise RuntimeError(
                f"TinyASR runner failed to initialize: {' '.join(ready)}"
            )
        atexit.register(runner.terminate)

        def transcribe(path):
            runner.stdin.write(f"{path}\n")
            runner.stdin.flush()
            result = runner.stdout.readline().rstrip("\n")
            if result.startswith("ERROR\t") or not result:
                raise RuntimeError(f"TinyASR failed: {result or 'runner exited'}")
            ttfo, _, _, text = result.split("\t", 3)
            return text, float(ttfo) if ttfo else None

        return transcribe

    if name == "zipformer-hindi-hinglish":
        raise RuntimeError(
            "Zipformer checkpoint is present, but this repo requires its Icefall Hindi recipe and Lhotse runtime; "
            "the user environment does not have those dependencies."
        )

    if name == "nemotron-multilingual":
        args = argparse.Namespace(
            tokens=NEMOTRON / "tokens.txt",
            encoder=NEMOTRON / "encoder.int8.onnx",
            decoder=NEMOTRON / "decoder.int8.onnx",
            joiner=NEMOTRON / "joiner.int8.onnx",
            provider="cpu",
        )
        recognizer = stt.create_recognizer(args)

        def transcribe(path):
            text, counters = stt.run(
                recognizer, path, CHUNK_MS, paced=False, render=False
            )
            return text, counters.summary()["ttfo_ms"]

        return transcribe

    if name.startswith("sravaani-"):
        from transformers import AutoModel

        from . import benchmark_sravaani_legacy as benchmark_sravaani

        model_dir = (
            SRA05
            if name == "sravaani-0.5-live"
            else root.parent / "models" / "sravaani-1.0-live"
        )
        model = (
            AutoModel.from_pretrained(model_dir, trust_remote_code=True)
            .to("cpu")
            .eval()
        )
        model.set_lookahead_ms(LOOKAHEAD_MS)

        def transcribe(path):
            text, timing = benchmark_sravaani.run_clip(
                model, path, CHUNK_MS, paced=False
            )
            return text, timing["ttfo_ms"]

        return transcribe

    from nemo.collections.asr.inference.factory.cache_aware_pipeline_builder import (
        CacheAwarePipelineBuilder,
    )
    from nemo.collections.asr.inference.streaming.framing.request_options import (
        ASRRequestOptions,
    )
    from nemo.utils import logging as nemo_logging
    from omegaconf import OmegaConf

    nemo_logging.set_verbosity(nemo_logging.ERROR)

    config = OmegaConf.create(
        {
            "asr": {
                "model_name": str((GAMA / "indic-streaming-stt.nemo").resolve()),
                "device": "cpu",
                "device_id": 0,
                "compute_dtype": "float32",
                "use_amp": False,
                "use_cuda_graphs": False,
                "decoding": {
                    "strategy": "greedy_batch",
                    "greedy": {"max_symbols": 10, "enable_per_stream_biasing": False},
                },
            },
            "asr_decoding_type": "rnnt",
            "pipeline_type": "cache_aware",
            "lang": "auto",
            "asr_output_granularity": "segment",
            "enable_itn": False,
            "enable_nmt": False,
            "return_tail_result": False,
            "confidence": {
                "aggregation": "mean",
                "method_cfg": {
                    "name": "entropy",
                    "entropy_type": "tsallis",
                    "entropy_norm": "exp",
                    "alpha": 0.5,
                },
            },
            "itn": {"batch_size": 32, "n_jobs": 1, "left_padding_size": 4},
            "endpointing": {"stop_history_eou": -1, "residue_tokens_at_end": 0},
            "streaming": {
                "sample_rate": SAMPLE_RATE,
                "att_context_size": None,
                "batch_size": 1,
                "num_slots": 1,
                "use_cache": True,
                "use_feat_cache": True,
                "chunk_size_in_secs": None,
                "word_boundary_tolerance": 4,
                "request_type": "frame",
                "flush_size_in_secs": 0.0,
            },
        }
    )
    pipeline = CacheAwarePipelineBuilder.build(config)

    def transcribe(path):
        requests = pipeline.get_request_generator()
        requests.set_audio_filepaths(
            [str(path)], [ASRRequestOptions(language_code="auto")]
        )
        started = perf_counter()
        ttfo_ms = None
        final_text = ""
        partial_text = ""
        for batch in requests:
            for output in pipeline.transcribe_step(batch):
                text = (
                    output.partial_transcript
                    or output.final_transcript
                    or output.current_step_transcript
                )
                if text and ttfo_ms is None:
                    ttfo_ms = round((perf_counter() - started) * 1000, 3)
                final_text += output.final_transcript
                partial_text = output.partial_transcript
        return final_text + partial_text, ttfo_ms

    return transcribe


def make_16k_wav(source: Path, target: Path) -> float:
    audio, rate = sf.read(source, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        mono = soxr.resample(mono, rate, SAMPLE_RATE)
    sf.write(target, mono, SAMPLE_RATE, subtype="PCM_16")
    return len(mono) * 1000 / SAMPLE_RATE


def run_model(
    name: str, items: list[dict], root: Path, results_root: Path, threads: int
) -> dict:
    result_file = "gama-streaming" if name == "gama" else name
    result_path = results_root / f"{result_file}.jsonl"
    result_path.parent.mkdir(exist_ok=True)
    saved = {}
    if result_path.exists():
        for line in result_path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                saved[row["clip"]] = row
            except (json.JSONDecodeError, KeyError):
                continue

    torch.set_num_threads(threads)
    print(f"loading {name} on CPU", file=sys.stderr)
    loaded_at = perf_counter()
    transcribe = make_backend(name, root)
    load_ms = round((perf_counter() - loaded_at) * 1000, 3)
    audio_dir = root / "audio"
    temp_dir = results_root / "tmp"
    temp_dir.mkdir(exist_ok=True)
    rows = []
    with result_path.open("a", encoding="utf-8") as output:
        for item in tqdm(
            items, desc=name, unit="clip", file=sys.stderr, dynamic_ncols=True
        ):
            if item["clip"] not in saved:
                prepared = temp_dir / "current-16k.wav"
                audio_ms = make_16k_wav(audio_dir / item["clip"], prepared)
                started = perf_counter()
                try:
                    hypothesis, ttfo_ms = transcribe(prepared)
                finally:
                    prepared.unlink(missing_ok=True)
                inference_ms = (perf_counter() - started) * 1000
                result = {
                    "clip": item["clip"],
                    "hypothesis": hypothesis.strip(),
                    "accuracy": stt.compute_error_rates(item["reference"], hypothesis),
                    "audio_ms": round(audio_ms, 3),
                    "inference_ms": round(inference_ms, 3),
                    "rtf": round(inference_ms / audio_ms, 4) if audio_ms else None,
                    "ttfo_ms": ttfo_ms,
                }
                output.write(json.dumps(result, ensure_ascii=False) + "\n")
                output.flush()
                saved[item["clip"]] = result
            rows.append(saved[item["clip"]])

    accuracy = benchmark.micro(rows)
    audio_total = sum(row["audio_ms"] for row in rows)
    infer_total = sum(row["inference_ms"] for row in rows)
    ttfo = sorted(row["ttfo_ms"] for row in rows if row["ttfo_ms"] is not None)
    return {
        "model": name,
        "mode": "offline_file"
        if name == "cohere-nano-hinglish-marathi"
        else "streaming",
        "metric_note": (
            "Model emits romanized Latin; raw WER/CER against CoSHE Devanagari references are not comparable."
            if name == "cohere-nano-hinglish-marathi"
            else None
        ),
        "clips": len(rows),
        "accuracy": accuracy,
        "total_audio_ms": round(audio_total, 3),
        "total_inference_ms": round(infer_total, 3),
        "mean_inference_ms": round(infer_total / len(rows), 3),
        "rtf": round(infer_total / audio_total, 4) if audio_total else None,
        "ttfo_p50_ms": round(median(ttfo), 3) if ttfo else None,
        "model_load_ms": load_ms,
        "model_files": {str(path): sha256(path) for path in model_files(name, root)},
        "results": str(result_path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Where to store per-clip JSONL and comparison.json; defaults to ROOT/results",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_NAMES,
        default=list(MODEL_NAMES[:-1]),
        metavar="MODEL",
        help="Models to evaluate; default runs all available backends",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate the first N clips after the full SSD stream is prepared",
    )
    parser.add_argument("--threads", type=int, default=min(os.cpu_count() or 1, 8))
    args = parser.parse_args()
    from transformers.utils import logging as transformers_logging

    transformers_logging.disable_progress_bar()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    items, revision = prepare_dataset(args.root)
    results_root = args.results_dir or args.root / "results"
    results_root.mkdir(parents=True, exist_ok=True)
    model_cache = Path(tempfile.gettempdir()) / "meow-coshe-benchmark-cache"
    model_cache.mkdir(exist_ok=True)
    os.environ["HF_HOME"] = str(model_cache)
    os.environ["HF_MODULES_CACHE"] = str(model_cache / "modules")
    if args.limit is not None:
        items = items[: args.limit]
    fingerprint = hashlib.sha256(
        "".join(
            f"{row['clip']}\0{row['source_sha256']}\0{row['reference']}\n"
            for row in items
        ).encode("utf-8")
    ).hexdigest()
    summaries = [
        run_model(name, items, args.root, results_root, args.threads)
        for name in args.models
    ]
    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "dataset": DATASET,
        "split": "eval",
        "revision": revision,
        "dataset_sha256": fingerprint,
        "clips": len(items),
        "platform": platform.platform(),
        "python": sys.version,
        "torch": torch.__version__,
        "summaries": summaries,
    }
    report = results_root / "comparison.json"
    report.write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"CoSHE-Eval — {len(items)} clips, dataset revision {revision[:10]}")
    print(
        f"{'model':<24} {'WER':>8} {'CER':>8} {'RTF':>8} {'TTFO p50':>12} {'mode':>14}"
    )
    for row in summaries:
        acc = row["accuracy"]
        ttfo = (
            f"{row['ttfo_p50_ms']:.0f} ms" if row["ttfo_p50_ms"] is not None else "n/a"
        )
        print(
            f"{row['model']:<24} {acc['wer']:>7.1%} {acc['cer']:>7.1%} "
            f"{row['rtf']:>8.3f} {ttfo:>12} {row['mode']:>14}"
        )
        if row["metric_note"]:
            print(f"  Note: {row['metric_note']}")
    print(
        f"Saved dataset under {args.root}; per-clip results and summary under {results_root}"
    )
    print(f"Summary: {report}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(
            "\nInterrupted; dataset and per-clip results can resume on the next run.",
            file=sys.stderr,
        )
        raise SystemExit(130)
