"""Make the validation split and explore the training part. The test file is not read."""

import json
import logging

from triage.config import load_config
from triage.data import load_messages
from triage.eda import plot_intent_counts, plot_lengths, plot_similar_intents, similar_intents
from triage.logging_utils import setup_logging
from triage.split import drop_conflicting, train_validation_split

logger = logging.getLogger("run_eda")


def main() -> None:
    """Write the split to data/processed and the summaries to reports."""
    config = load_config()
    setup_logging(config.paths["logs_dir"])
    full = load_messages(config.paths["raw_dir"] / "train.csv")
    clean = drop_conflicting(full)
    train, valid = train_validation_split(clean, config.split["validation_fraction"], config.seed)

    processed = config.paths["processed_dir"]
    processed.mkdir(parents=True, exist_ok=True)
    train.to_csv(processed / "train.csv", index=False)
    valid.to_csv(processed / "valid.csv", index=False)

    figures = config.paths["reports_dir"] / "figures"
    pairs = similar_intents(train)
    plot_intent_counts(train, figures / "intent_counts.png")
    plot_lengths(train, figures / "message_lengths.png")
    plot_similar_intents(pairs, figures / "similar_intents.png")

    counts, valid_counts = train["category"].value_counts(), valid["category"].value_counts()
    report = {
        "removed_conflicting_rows": len(full) - len(clean),
        "train_rows": len(train),
        "validation_rows": len(valid),
        "train_per_intent_min_max": [int(counts.min()), int(counts.max())],
        "validation_per_intent_min_max": [int(valid_counts.min()), int(valid_counts.max())],
        "validation_intents": int(valid["category"].nunique()),
        "most_similar_intents": pairs.to_dict(orient="records"),
    }
    (config.paths["reports_dir"] / "eda.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    logger.info("%s", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
