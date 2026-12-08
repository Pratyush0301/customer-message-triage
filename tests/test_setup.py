import pytest
import yaml

from triage.config import DEFAULT_CONFIG, load_config
from triage.seed import set_seed


def write(tmp_path, change):
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    change(raw)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_default_config_loads():
    config = load_config()
    assert config.data["intents"] == 77
    assert config.paths["raw_dir"].is_absolute()


def test_missing_section_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="routing"):
        load_config(write(tmp_path, lambda raw: raw.pop("routing")))


def test_bad_validation_fraction_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="validation_fraction"):
        load_config(write(tmp_path, lambda raw: raw["split"].update(validation_fraction=1.0)))


def test_seed_repeats_random_numbers():
    assert set_seed(1).random() == set_seed(1).random()
