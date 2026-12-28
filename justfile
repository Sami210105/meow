set shell := ["zsh", "-cu"]
set export

UV_CACHE_DIR := "/tmp/meow-uv-cache"

setup:
    uv sync --dev

setup-research:
    uv sync --dev --group research

dataset directory *args:
    research/audio/data/acquisition/run.sh {{directory}} {{args}}

format:
    uv run --locked ruff check --fix .
    uv run --locked ruff format .
    cargo fmt --manifest-path research/audio/runtimes/tinyasr/Cargo.toml

fix: format

lint:
    uv run --locked ruff check src/meow/logger.py research tests
    uv run --locked ruff format --check src/meow/logger.py research tests
    uv run --locked flake8 --require-plugins flake8-sections --select=SCT --extend-exclude=.venv,.benchmark-venv,artifacts,target,src/meow/audio,research,tests

typecheck:
    uv run --locked ty check research/audio/benchmarks/runner.py research/audio/benchmarks/schemas.py research/audio/benchmarks/metrics tests/unit

dependencies:
    uv lock --check
    uv run --locked deptry . --known-first-party meow --extend-exclude research --extend-exclude src/meow/audio --per-rule-ignores 'DEP002=fastapi|librosa|numpy|openai|pipecat-ai|python-dotenv|soundfile|uvicorn'

test:
    PYTHONPATH=. uv run --locked --group research pytest

coverage:
    PYTHONPATH=. uv run --locked pytest --cov=src/meow --cov-report=term-missing

security:
    uv audit

deadcode:
    uv run --locked skylos . --confidence 90

diagnostics:
    uv run --locked skylos . -a

rust:
    cargo fmt --manifest-path research/audio/runtimes/tinyasr/Cargo.toml -- --check
    cargo clippy --manifest-path research/audio/runtimes/tinyasr/Cargo.toml --all-targets -- -D warnings
    cargo test --manifest-path research/audio/runtimes/tinyasr/Cargo.toml

check: lint typecheck

ci: check dependencies test rust

clean:
    find . -type d -name __pycache__ -prune -exec rm -rf {} +
    find . -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete
    find research -type d -name target -prune -exec rm -rf {} +
