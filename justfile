set shell := ["sh", "-cu"]
set export

UV_CACHE_DIR := "/tmp/meow-uv-cache"

setup:
    uv sync --dev

setup-research:
    uv sync --dev --group research

dataset directory *args:
    research/audio/data/acquisition/run.sh {{directory}} {{args}}

format:
    find src research tests -type f -name '*.py' -print0 2>/dev/null | xargs -0 -r uv run --locked ruff check --fix
    find src research tests -type f -name '*.py' -print0 2>/dev/null | xargs -0 -r uv run --locked ruff format
    if [ -f research/audio/runtimes/tinyasr/Cargo.toml ]; then cargo fmt --manifest-path research/audio/runtimes/tinyasr/Cargo.toml; fi

fix: format

lint:
    find src research tests -type f -name '*.py' -not -path 'src/meow/voice/*' -print0 2>/dev/null | xargs -0 -r uv run --locked ruff check
    find src research tests -type f -name '*.py' -not -path 'src/meow/voice/*' -print0 2>/dev/null | xargs -0 -r uv run --locked ruff format --check
    uv run --locked flake8 --require-plugins flake8-sections --select=SCT --extend-exclude=.venv,.benchmark-venv,artifacts,target,src/meow/audio,src/meow/voice,research,tests

typecheck:
    find src research tests -type f -name '*.py' -print0 2>/dev/null | xargs -0 -r uv run --locked ty check

dependencies:
    uv lock --check
    uv run --locked deptry . --known-first-party meow --extend-exclude research --extend-exclude src/meow/audio --per-rule-ignores 'DEP002=fastapi|librosa|numpy|openai|pipecat-ai|python-dotenv|soundfile|uvicorn'

test:
    if find tests -type f -name '*.py' -print -quit 2>/dev/null | grep -q .; then PYTHONPATH=. uv run --locked --group research pytest; fi

coverage:
    if find tests -type f -name '*.py' -print -quit 2>/dev/null | grep -q .; then PYTHONPATH=. uv run --locked pytest --cov=src/meow --cov-report=term-missing; fi

security:
    uv audit

deadcode:
    uv run --locked skylos . --confidence 90

diagnostics:
    uv run --locked skylos . -a

rust:
    if [ -f research/audio/runtimes/tinyasr/Cargo.toml ]; then cargo fmt --manifest-path research/audio/runtimes/tinyasr/Cargo.toml -- --check && cargo clippy --manifest-path research/audio/runtimes/tinyasr/Cargo.toml --all-targets -- -D warnings && cargo test --manifest-path research/audio/runtimes/tinyasr/Cargo.toml; fi

check: lint typecheck

ci: check dependencies test rust

clean:
    find . -type d -name __pycache__ -prune -exec rm -rf {} +
    find . -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete
    find research -type d -name target -prune -exec rm -rf {} + 2>/dev/null || true
