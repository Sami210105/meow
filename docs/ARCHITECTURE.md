## Voice
# Architecture

Production and research are separate dependency and import boundaries.

`src/meow/audio/` contains the runtime pipeline only. It must not import from
`research/`. Research code lives under `research/audio/` and may depend on
model, dataset, and training frameworks that are not installed with the
production application.

The benchmark runner composes three independent contracts: model adapters
return raw text and timing, dataset adapters yield audio items and references,
and metric scorers consume reference and hypothesis text. The runner owns
lifecycle, error isolation, provenance, and artifact writing.

Every run uses the seven-file structure under `artifacts/audio/runs/<run-id>/`.
Historical results were normalized into this same structure without inventing
metadata.
