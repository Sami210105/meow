# Meow

Meow contains a production audio pipeline and separate audio research infrastructure.

## Layout

- `src/meow/audio/` — production audio pipeline.
- `research/audio/` — dataset, benchmark, runtime, recording, and training tooling.
- `tests/` — unit, integration, and research tests.
- `artifacts/audio/` — local datasets, model weights, checkpoints, and canonical run outputs; ignored by Git.
- `docs/` — architecture, engineering, references, plans, and study notes.

## Development

```sh
just setup
just check
just test
just rust
```

Install research dependencies with `just setup-research`.

Each benchmark run is written to `artifacts/audio/runs/<run-id>/` with
configuration, environment, raw predictions, metrics, bucket summaries,
errors, and logs.
