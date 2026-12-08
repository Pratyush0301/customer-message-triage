"""Load and validate the project configuration."""

from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"
SECTIONS = ("seed", "paths", "data", "split", "routing", "transformer", "llm")


@dataclass(frozen=True)
class Config:
    """Validated settings. Paths are absolute."""

    seed: int
    paths: dict[str, Path]
    data: dict
    split: dict
    routing: dict
    transformer: dict
    llm: dict


def load_config(path: Path = DEFAULT_CONFIG) -> Config:
    """Read the YAML file and fail early on missing or inconsistent settings."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    missing = [name for name in SECTIONS if name not in raw]
    if missing:
        raise ValueError(f"Missing config sections: {missing}")
    if not 0 < raw["split"]["validation_fraction"] < 1:
        raise ValueError("validation_fraction must be strictly between 0 and 1")
    if not 0 < raw["routing"]["target_accuracy"] <= 1:
        raise ValueError("target_accuracy must be above 0 and at most 1")
    return Config(
        seed=int(raw["seed"]),
        paths={name: PROJECT_ROOT / value for name, value in raw["paths"].items()},
        data=raw["data"],
        split=raw["split"],
        routing=raw["routing"],
        transformer=raw["transformer"],
        llm=raw["llm"],
    )
