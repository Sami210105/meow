"""Run any registered audio model against any registered dataset."""

import argparse
from pathlib import Path

from .registry import make_dataset, make_model
from .runner import BenchmarkRunner
from .schemas import RunConfig

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODELS = ROOT / "artifacts" / "audio" / "models"
DEFAULT_DATASETS = ROOT / "artifacts" / "audio" / "datasets"
DEFAULT_RUNS = ROOT / "artifacts" / "audio" / "runs"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("nemotron", "tinyasr", "gama", "sravaani"), required=True
    )
    parser.add_argument(
        "--dataset", choices=("personal", "coshe", "voicecodebench"), required=True
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--metric", action="append", dest="metrics", default=None)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--run-id")
    parser.add_argument(
        "--runtime-dir",
        type=Path,
        default=ROOT / "research" / "audio" / "runtimes" / "tinyasr",
    )
    parser.add_argument("--unpaced", action="store_true")
    args = parser.parse_args()

    model = make_model(
        args.model, args.model_dir, runtime_dir=args.runtime_dir, paced=not args.unpaced
    )
    dataset = make_dataset(args.dataset, args.dataset_root)
    config = RunConfig(
        model=args.model,
        dataset=args.dataset,
        metrics=tuple(args.metrics or ("wer", "cer")),
        options=vars(args),
    )
    run_dir = BenchmarkRunner(DEFAULT_RUNS, model, dataset, config).run(
        args.limit, args.run_id
    )
    print(run_dir)


if __name__ == "__main__":
    main()
