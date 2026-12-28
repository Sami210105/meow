"""Registries that keep model and dataset selection independent."""

from pathlib import Path

from .adapters.gama import GamaAdapter
from .adapters.nemotron import NemotronAdapter
from .adapters.sravaani import SraVaaniAdapter
from .adapters.tinyasr import TinyASRAdapter
from .datasets.coshe import CoSHEDataset
from .datasets.personal import PersonalDataset
from .datasets.voicecodebench import VoiceCodeBenchDataset


def make_dataset(name: str, root: Path):
    datasets = {
        "personal": PersonalDataset,
        "coshe": CoSHEDataset,
        "voicecodebench": VoiceCodeBenchDataset,
    }
    try:
        return datasets[name](root)
    except KeyError as exc:
        raise ValueError(f"Unknown dataset: {name}") from exc


def make_model(name: str, model_dir: Path, **options):
    runtime_dir = options.pop("runtime_dir", None)
    models = {
        "nemotron": NemotronAdapter,
        "tinyasr": TinyASRAdapter,
        "gama": GamaAdapter,
        "sravaani": SraVaaniAdapter,
    }
    try:
        factory = models[name]
    except KeyError as exc:
        raise ValueError(f"Unknown model: {name}") from exc
    if name == "tinyasr":
        return factory(model_dir, runtime_dir, **options)
    return factory(model_dir, **options)
