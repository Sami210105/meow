import argparse
import json
import sys
import wave
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
import sherpa_onnx
import sounddevice as sd

from .metrics.error_rates import compute_error_rates

# Stage names are the pipeline hops we time separately; each answers "where did
# the latency go?" so a slow hop isn't blamed on the model by elimination.
STAGE_NAMES = ("prep_ms", "accept_ms", "decode_ms", "result_ms", "render_ms")
PERCENTILES = (50, 95, 99)


def assert_file_exists(filename: Path):
    assert filename.is_file(), f"{filename} does not exist."


MODEL_PATH = (
    Path(__file__).resolve().parents[3]
    / "artifacts"
    / "audio"
    / "models"
    / "nemotron-3.5-asr-streaming-0.6b-560ms-int8"
)
EVAL_DIR = (
    Path(__file__).resolve().parents[3]
    / "artifacts"
    / "audio"
    / "datasets"
    / "personal-en"
)


class PerfCounters:
    """Accumulates per-chunk timings so latency can be attributed to one stage.

    WHY: per-chunk averages can look healthy while user perception is sluggish,
    so every stage reports percentiles (p50/p95/p99) and max rather than a mean
    — perceived lag lives in the tail. The class also anchors wall-clock
    milestones (TTFO, flush cost, end-of-audio -> settled text) and derives
    Real-Time Factor, which tells you whether compute headroom exists before
    audio drifts in an unpaced run.
    """

    def __init__(self) -> None:
        self._stages: dict[str, list[float]] = {name: [] for name in STAGE_NAMES}
        self._decode_iters: list[int] = []
        self._audio_ms: list[float] = []
        # perf_counter() anchors; None means the milestone never happened.
        self.t_stream_start: float | None = None
        self.t_first_non_empty: float | None = None
        self.t_last_audio: float | None = None
        self.t_final_text: float | None = None
        self.flush_ms: float = 0.0
        self.flush_iters: int = 0

    def mark_stream_start(self) -> None:
        """Anchor TTFO: clock starts just before the first sample is accepted."""
        self.t_stream_start = perf_counter()

    def mark_first_non_empty(self) -> None:
        """Anchor TTFO on the first non-empty result (first wins)."""
        if self.t_first_non_empty is None:
            self.t_first_non_empty = perf_counter()

    def mark_audio_accepted(self) -> None:
        """Overwritten every chunk; the last call is the final audio sample."""
        self.t_last_audio = perf_counter()

    def mark_final_text(self) -> None:
        """Anchor end-of-audio -> settled transcript, right after last get_result."""
        self.t_final_text = perf_counter()

    def record_chunk(
        self,
        prep_ms: float,
        accept_ms: float,
        decode_ms: float,
        decode_iters: int,
        result_ms: float,
        render_ms: float | None,
        audio_ms: float,
    ) -> None:
        """Append one input chunk's stage timings."""
        self._stages["prep_ms"].append(prep_ms)
        self._stages["accept_ms"].append(accept_ms)
        self._stages["decode_ms"].append(decode_ms)
        self._stages["result_ms"].append(result_ms)
        # render_ms is None when nothing was emitted; only real emissions count
        # so zero-render chunks don't dilute the render percentile.
        if render_ms is not None:
            self._stages["render_ms"].append(render_ms)
        self._decode_iters.append(decode_iters)
        self._audio_ms.append(audio_ms)

    def record_render(self, render_ms: float) -> None:
        """Count the final transcript emission as a render too."""
        self._stages["render_ms"].append(render_ms)

    def record_flush(self, flush_ms: float, flush_iters: int) -> None:
        """Record input_finished() + drain decode loop + final get_result."""
        self.flush_ms = flush_ms
        self.flush_iters = flush_iters

    @staticmethod
    def _stage_stats(values: list[float]) -> dict:
        """Sum/percentiles/max for one stage; percentiles, never a bare mean."""
        if not values:
            return {"count": 0, "sum_ms": 0.0}
        arr = np.asarray(values, dtype=np.float64)
        stats = {
            "count": int(arr.size),
            "sum_ms": round(float(arr.sum()), 3),
        }
        for q in PERCENTILES:
            stats[f"p{q}_ms"] = round(float(np.percentile(arr, q)), 3)
        stats["max_ms"] = round(float(arr.max()), 3)
        return stats

    @staticmethod
    def _elapsed(start: float | None, end: float | None) -> float | None:
        """Milliseconds between two anchors, or None if an anchor is missing."""
        if start is None or end is None:
            return None
        return round((end - start) * 1000, 3)

    def summary(self) -> dict:
        """Machine-readable aggregate feeding both the table and JSON output."""
        stages = {name: self._stage_stats(vals) for name, vals in self._stages.items()}
        total_audio_ms = sum(self._audio_ms)
        decode_sum = stages["decode_ms"]["sum_ms"]
        accept_sum = stages["accept_ms"]["sum_ms"]
        iters = self._decode_iters

        return {
            "chunks": len(self._audio_ms),
            "audio_ms_total": round(total_audio_ms, 3),
            "stages": stages,
            "decode_iters": {
                "total": int(sum(iters)),
                "mean": round(float(np.mean(iters)), 3) if iters else 0.0,
                "max": int(max(iters)) if iters else 0,
                # 0 iters on a tick means the chunk didn't fill a decode frame;
                # >=2 means a catch-up burst — both explain spiky decode_ms.
                "idle_chunks": sum(1 for i in iters if i == 0),
            },
            "ttfo_ms": self._elapsed(self.t_stream_start, self.t_first_non_empty),
            "flush_ms": round(self.flush_ms, 3),
            "flush_iters": self.flush_iters,
            "end_of_audio_to_final_ms": self._elapsed(
                self.t_last_audio, self.t_final_text
            ),
            # RTF = model time / audio time. In unpaced mode anything near 1.0
            # guarantees eventual drift in real time.
            "rtf_decode": (
                round(decode_sum / total_audio_ms, 4) if total_audio_ms else None
            ),
            "rtf_accept_decode": (
                round((accept_sum + decode_sum) / total_audio_ms, 4)
                if total_audio_ms
                else None
            ),
        }


def format_report(stats: dict, chunk_ms: int, paced: bool) -> str:
    """Human-readable report for stderr, keeping stdout reserved for transcript."""
    lines = [
        "STT perf report",
        (
            f"  chunks={stats['chunks']} chunk_ms={chunk_ms} paced={paced} "
            f"audio_total={stats['audio_ms_total']:.1f} ms"
        ),
        (
            f"  {'stage':<12} {'n':>5} {'sum_ms':>10} "
            f"{'p50_ms':>9} {'p95_ms':>9} {'p99_ms':>9} {'max_ms':>9}"
        ),
    ]
    for name in STAGE_NAMES:
        s = stats["stages"][name]
        lines.append(
            f"  {name:<12} {s['count']:>5} "
            + (
                f"{s['sum_ms']:>10.2f} {s['p50_ms']:>9.2f} {s['p95_ms']:>9.2f} "
                f"{s['p99_ms']:>9.2f} {s['max_ms']:>9.2f}"
                if s["count"]
                else f"{'-':>10} {'-':>9} {'-':>9} {'-':>9} {'-':>9}"
            )
        )

    lines.append("\n")
    di = stats["decode_iters"]
    lines.append(
        f"  decode_iters total={di['total']} mean={di['mean']} "
        f"max={di['max']} idle_chunks={di['idle_chunks']}"
    )
    ttfo = stats["ttfo_ms"]
    lines.append(
        f"  ttfo_ms={ttfo if ttfo is not None else 'n/a'} (first non-empty result - stream start)"
    )
    lines.append(
        f"  flush_ms={stats['flush_ms']} flush_iters={stats['flush_iters']} "
        "(input_finished + drain + final get_result)"
    )
    eou = stats["end_of_audio_to_final_ms"]
    lines.append(f"  end_of_audio_to_final_ms={eou if eou is not None else 'n/a'}")

    rtf_d = stats["rtf_decode"]
    rtf_ad = stats["rtf_accept_decode"]
    rtf_note = (
        " (paced run is sleep-limited; run --unpaced for compute headroom)"
        if paced
        else ""
    )
    lines.append(f"  rtf_decode={rtf_d} rtf_accept_decode={rtf_ad}{rtf_note}")

    acc = stats.get("accuracy")
    if acc:
        we, ce = acc["word_errors"], acc["char_errors"]
        lines.append(
            f"  wer={acc['wer'] * 100:.1f}% "
            f"({we['sub']} sub / {we['del']} del / {we['ins']} ins "
            f"of {acc['ref_words']} ref words)"
        )
        lines.append(
            f"  cer={acc['cer'] * 100:.1f}% "
            f"({ce['sub']} sub / {ce['del']} del / {ce['ins']} ins "
            f"of {acc['ref_chars']} ref chars)"
        )
    return "\n".join(lines)


def add_model_args(parser: argparse.ArgumentParser) -> None:
    """Model/provider options shared by stt.py's single run and benchmark.py."""
    model_files = {
        "tokens": "tokens.txt",
        "encoder": "encoder.int8.onnx",
        "decoder": "decoder.int8.onnx",
        "joiner": "joiner.int8.onnx",
    }
    for name, filename in model_files.items():
        parser.add_argument(f"--{name}", type=Path, default=MODEL_PATH / filename)
    parser.add_argument("--provider", default="cpu", help="Valid values: cpu, cuda")


def get_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    add_model_args(parser)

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
        "--stats-json",
        type=Path,
        default=None,
        metavar="PATH",
        help="Write the aggregate stats as JSON to PATH (stdout carries the transcript, so it goes to a file)",
    )

    parser.add_argument(
        "--wav",
        type=Path,
        default=EVAL_DIR / "nat_01.wav",
        help="Audio file to transcribe",
    )

    parser.add_argument(
        "--reference",
        type=str,
        default=None,
        help="Ground-truth transcript for --wav (enables WER/CER); "
        "defaults to a sidecar <wav>.txt when one exists",
    )

    return parser.parse_args()


def create_recognizer(args):
    for path in (args.tokens, args.encoder, args.decoder, args.joiner):
        assert_file_exists(path)
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(args.tokens),
        encoder=str(args.encoder),
        decoder=str(args.decoder),
        joiner=str(args.joiner),
        provider=args.provider,
        sample_rate=16000,
        feature_dim=80,
    )


def elapsed_ms(operation):
    """Run one stage and return its value with elapsed wall time in ms."""
    started = perf_counter()
    result = operation()
    return result, (perf_counter() - started) * 1000


def load_wav(filepath: Path):
    assert_file_exists(filepath)

    with wave.open(str(filepath), "rb") as file:
        sample_rate = file.getframerate()
        channels = file.getnchannels()
        width = file.getsampwidth()
        frames = file.readframes(file.getnframes())

    if width == 2:
        pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif width == 4:
        pcm = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width: {width}")

    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    return sample_rate, np.ascontiguousarray(pcm, dtype=np.float32)


def run(
    recognizer: sherpa_onnx.OnlineRecognizer,
    wav_path: Path,
    chunk_ms: int,
    paced: bool,
    chunk_stats: bool = False,
    render: bool = True,
) -> tuple[str, PerfCounters]:
    """Stream a wav through the recognizer, timing every pipeline stage.

    Returns the final transcript plus the counters so the caller can report
    percentiles, TTFO, flush cost and RTF instead of a single wall-clock number.
    render=False suppresses transcript output (benchmark mode: stdout carries
    the result table, so per-chunk \r redraws would corrupt it).
    """
    sample_rate, pcm = load_wav(wav_path)
    step = max(1, int(sample_rate * chunk_ms / 1000))
    chunks_s = step / sample_rate

    stream = recognizer.create_stream()
    counters = PerfCounters()
    last_text = ""
    next_deadline = perf_counter()

    counters.mark_stream_start()
    for chunk_idx, start in enumerate(range(0, len(pcm), step)):
        if paced:
            now = perf_counter()

            if now < next_deadline:
                sleep(next_deadline - now)

            next_deadline += chunks_s

        # Slicing a contiguous PCM array is a view, so no measurable prep stage.
        chunk = pcm[start : start + step]

        # Accept includes feature extraction and any internal resampling.
        _, accept_ms = elapsed_ms(
            lambda chunk=chunk: stream.accept_waveform(sample_rate, chunk)
        )
        counters.mark_audio_accepted()

        def decode_ready_frames() -> int:
            iterations = 0
            while recognizer.is_ready(stream):
                recognizer.decode_stream(stream)
                iterations += 1
            return iterations

        decode_iters, decode_ms = elapsed_ms(decode_ready_frames)
        text, result_ms = elapsed_ms(lambda: recognizer.get_result(stream).strip())
        prep_ms = 0.0

        if text:
            counters.mark_first_non_empty()

        render_ms = None
        if text and text != last_text:
            last_text = text
            # Render: stdout/UI/IPC emission; flush=True stalls masquerade
            # as model slowness if this isn't timed separately.
            if render:
                t0 = perf_counter()
                print(f"\r{text}", end="", flush=True)
                render_ms = (perf_counter() - t0) * 1000

        audio_ms = len(chunk) / sample_rate * 1000
        counters.record_chunk(
            prep_ms, accept_ms, decode_ms, decode_iters, result_ms, render_ms, audio_ms
        )

        if chunk_stats:
            print(
                f"chunk={chunk_idx} prep={prep_ms:.2f} accept={accept_ms:.2f} "
                f"decode={decode_ms:.2f} iters={decode_iters} "
                f"result={result_ms:.2f} render={render_ms or 0.0:.2f}",
                file=sys.stderr,
            )

    # Flush: tail-word lag and end-of-turn stall live here.
    def flush_stream() -> tuple[str, int]:
        stream.input_finished()
        iterations = 0
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
            iterations += 1
        return recognizer.get_result(stream).strip(), iterations

    (final_text, flush_iters), flush_ms = elapsed_ms(flush_stream)
    counters.record_flush(flush_ms, flush_iters)
    counters.mark_final_text()

    if render:
        t0 = perf_counter()
        print(f"\r{final_text}", flush=True)
        counters.record_render((perf_counter() - t0) * 1000)

    return final_text, counters


def resolve_reference(args) -> str | None:
    """Ground truth for WER/CER: explicit --reference wins, else eval naming.

    Checks <stem>_ground_truth.txt (personal corpus convention) before the plain
    sidecar <stem>.txt so benchmark files and quick test wavs can coexist.
    """
    if args.reference:
        return args.reference
    for candidate in (
        args.wav.with_name(f"{args.wav.stem}_ground_truth.txt"),
        args.wav.with_suffix(".txt"),
    ):
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8")
    return None


def main():
    args = get_args()

    devices = sd.query_devices()

    if len(devices) == 0:
        print("No microphone devices found.", file=sys.stderr)
        sys.exit(0)

    recognizer = create_recognizer(args)

    paced = not args.unpaced
    final_text, counters = run(
        recognizer,
        args.wav,
        chunk_ms=args.chunk_ms,
        paced=paced,
        chunk_stats=args.chunk_stats,
    )

    stats = counters.summary()
    reference = resolve_reference(args)
    if reference is not None:
        stats["accuracy"] = compute_error_rates(reference, final_text)

    print(format_report(stats, chunk_ms=args.chunk_ms, paced=paced), file=sys.stderr)

    if args.stats_json is not None:
        args.stats_json.write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExiting...")
        sys.exit(0)
