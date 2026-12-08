"""Download BANKING77, verify it and write a summary of the checks."""

import json
import logging

from triage.config import load_config
from triage.data import (
    DataError,
    check_data,
    download,
    load_categories,
    load_messages,
    verify_checksum,
)
from triage.logging_utils import setup_logging

logger = logging.getLogger("prepare_data")


def main() -> None:
    """Fetch the three files, compare them with the config and report."""
    config = load_config()
    setup_logging(config.paths["logs_dir"])
    raw_dir = config.paths["raw_dir"]
    expected = config.data.get("sha256") or {}
    for name in config.data["files"]:
        path = download(f"{config.data['base_url']}/{name}", raw_dir / name)
        digest = verify_checksum(path, expected.get(name))
        logger.info("%s: %d bytes, sha256 %s", name, path.stat().st_size, digest)
    report = check_data(
        load_messages(raw_dir / "train.csv"),
        load_messages(raw_dir / "test.csv"),
        load_categories(raw_dir / "categories.json"),
    )
    for key in ("train_rows", "test_rows", "intents"):
        if report[key] != config.data[key]:
            raise DataError(f"{key}: expected {config.data[key]}, found {report[key]}")
    reports_dir = config.paths["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "data_checks.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for key, value in report.items():
        logger.info("%s: %s", key, value)


if __name__ == "__main__":
    main()
