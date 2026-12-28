from .error_rates import CERScorer, WERScorer


def get_scorers(names: tuple[str, ...]):
    scorers = {"wer": WERScorer(), "cer": CERScorer()}
    missing = [name for name in names if name not in scorers]
    if missing:
        raise ValueError(
            f"Metrics not implemented in this repository: {', '.join(missing)}"
        )
    return [scorers[name] for name in names]
