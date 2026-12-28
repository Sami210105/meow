# Repository instructions

- Keep production code under `src/meow/`; production code must not import `research`.
- Keep audio research under `research/audio/` and use independent model, dataset, and metric interfaces.
- Use `just` for formatting, linting, type checking, tests, security, and Rust checks.
- Keep generated datasets, model weights, checkpoints, and benchmark runs under ignored `artifacts/`.
- Preserve downloader resumability and historical run artifacts.
- Do not commit generated artifacts or local model files.
