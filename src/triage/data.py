"""Download, verify, load and check the BANKING77 files."""

import hashlib
import json
import logging
import urllib.request
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class DataError(ValueError):
    """Raised when a data file is unusable."""


def download(url: str, destination: Path) -> Path:
    """Download ``url`` unless the file exists.

    Data goes to a ``.part`` file first, so an interrupted download is never mistaken
    for a complete one.
    """
    if destination.exists():
        logger.info("Using existing file %s", destination.name)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    logger.info("Downloading %s", url)
    with urllib.request.urlopen(url, timeout=60) as response:
        partial.write_bytes(response.read())
    partial.replace(destination)
    return destination


def verify_checksum(path: Path, expected: str | None) -> str:
    """Return the file's SHA-256, raising if it differs from a recorded value."""
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected and actual != expected.lower():
        raise DataError(f"Checksum mismatch for {path.name}: expected {expected}, got {actual}")
    return actual


def load_messages(path: Path) -> pd.DataFrame:
    """Read a CSV with the columns ``text`` and ``category``."""
    frame = pd.read_csv(path)
    if list(frame.columns) != ["text", "category"]:
        raise DataError(f"{path.name}: unexpected columns {list(frame.columns)}")
    if frame.isna().any().any() or (frame["text"].str.strip() == "").any():
        raise DataError(f"{path.name}: empty text or category")
    return frame


def load_categories(path: Path) -> list[str]:
    """Read the list of intent names."""
    categories = json.loads(path.read_text(encoding="utf-8"))
    if len(categories) != len(set(categories)):
        raise DataError("Category names are not unique")
    return categories


def normalise(text: pd.Series) -> pd.Series:
    """Lower case, without punctuation or extra spaces, to find near-identical messages."""
    cleaned = text.str.lower().str.replace(r"[^\w\s]", " ", regex=True)
    return cleaned.str.split().str.join(" ")


def check_data(train: pd.DataFrame, test: pd.DataFrame, categories: list[str]) -> dict:
    """Summarise sizes, label coverage, duplicates and message lengths."""
    for name, frame in (("train", train), ("test", test)):
        unknown = set(frame["category"]) - set(categories)
        if unknown:
            raise DataError(f"{name}: unknown categories {sorted(unknown)}")
    train_key, test_key = normalise(train["text"]), normalise(test["text"])
    labels_per_text = train["category"].groupby(train_key).nunique()
    words = pd.concat([train["text"], test["text"]]).str.split().str.len()
    train_counts = train["category"].value_counts().reindex(categories, fill_value=0)
    test_counts = test["category"].value_counts().reindex(categories, fill_value=0)
    return {
        "train_rows": len(train),
        "test_rows": len(test),
        "intents": len(categories),
        "train_per_intent_min_max": [int(train_counts.min()), int(train_counts.max())],
        "test_per_intent_min_max": [int(test_counts.min()), int(test_counts.max())],
        "train_repeated_messages": int(train_key.duplicated().sum()),
        "train_messages_with_two_labels": int((labels_per_text > 1).sum()),
        "test_messages_also_in_train": int(test_key.isin(set(train_key)).sum()),
        "words_median_p95_max": [
            int(words.median()), int(words.quantile(0.95)), int(words.max())
        ],
    }
