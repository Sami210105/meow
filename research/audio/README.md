# Audio experiments

Standalone tools live here; runtime interfaces and implementation belong in
`src/meow/audio/`. Shared evaluation recordings and references stay in
`artifacts/audio/datasets/personal-en/`.

Run from the repository root:

```sh
uv run python -m research.audio.benchmarks.stt_legacy --wav artifacts/audio/datasets/personal-en/nat_01.wav
uv run python -m research.audio.benchmarks.runner_legacy
```

Launch the fixed-folder recorder at `http://127.0.0.1:8765/`:

```sh
uv run python -m experiments.audio.recorder_server
```

The recorder reads and writes `artifacts/audio/datasets/personal-en` through this local server. Existing
WAVs can be replayed from the clip list; a new take replaces one only after
**Accept & save**.

Benchmark runs live under `artifacts/audio/runs/<run-id>/`. Model files used by
these scripts live in `artifacts/audio/models/`.
