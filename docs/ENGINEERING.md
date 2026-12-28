# Engineering workflow

Use `just` as the repository entry point for setup, formatting, checks, tests,
security, and Rust verification. Production dependencies are declared in the
main project group; research and benchmark dependencies are in the `research`
group.

Generated datasets, model weights, checkpoints, and benchmark outputs belong
under `artifacts/` and are ignored by Git. Preserve private recordings,
historical run artifacts, and resumable downloader state.

The TinyASR runtime is formatted, linted, and tested with Cargo through
`just rust`.
