"""Hide some intents from training and see whether their messages are handed to a person."""

import json
import logging

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from triage.baseline import build
from triage.config import load_config
from triage.data import load_categories, load_messages
from triage.eda import plot_unfamiliar
from triage.logging_utils import setup_logging
from triage.metrics import coverage_at_accuracy
from triage.transformer import fetch_model, predict_proba, train

logger = logging.getLogger("run_unfamiliar")
ROUNDS, HIDDEN = 3, 11  # three different groups of hidden intents


def score(confidence, correct, known, target: float) -> dict:
    """The threshold is picked on familiar messages only, as it would be in practice."""
    share, threshold = coverage_at_accuracy(confidence[known], correct[known], target)
    routed = confidence >= threshold if threshold is not None else np.zeros(len(known), bool)
    return {
        "accuracy_on_familiar": float(correct[known].mean()),
        "familiar_routed": share,
        "unfamiliar_routed_anyway": float(routed[~known].mean()),
        "accuracy_of_routed_all_messages": float(correct[routed].mean()),
        "separation_auroc": float(roc_auc_score(known, confidence)),
    }


def main() -> None:
    """Train both models without the hidden intents, then score all validation messages."""
    config = load_config()
    setup_logging(config.paths["logs_dir"])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    processed, reports = config.paths["processed_dir"], config.paths["reports_dir"]
    train_set = load_messages(processed / "train.csv")
    valid = load_messages(processed / "valid.csv")
    categories = sorted(load_categories(config.paths["raw_dir"] / "categories.json"))
    shuffled = np.random.default_rng(config.seed).permutation(categories)
    chosen = json.loads((reports / "baseline.json").read_text(encoding="utf-8"))["chosen"]
    settings = config.transformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    folder = fetch_model(
        settings["model"], settings["revision"], config.paths["models_dir"] / "hf"
    )
    target = config.routing["target_accuracy"]
    truth = valid["category"].to_numpy()

    rounds, pooled = [], {True: [], False: []}
    for number in range(ROUNDS):
        hidden = set(shuffled[number * HIDDEN : (number + 1) * HIDDEN])
        kept = train_set[~train_set["category"].isin(hidden)]
        names = np.array(sorted(set(categories) - hidden))
        known = ~valid["category"].isin(hidden).to_numpy()

        linear = build(chosen["features"], chosen["C"]).fit(kept["text"], kept["category"])
        model, tokenizer = train(
            folder,
            kept["text"].tolist(),
            np.searchsorted(names, kept["category"].to_numpy()),
            len(names),
            settings,
            config.seed,
            device,
        )
        probabilities = {
            "TF-IDF + logistic regression": (
                linear.predict_proba(valid["text"]),
                linear.classes_,
            ),
            "Transformer": (
                predict_proba(
                    model, tokenizer, valid["text"].tolist(), settings["max_length"], device
                ),
                names,
            ),
        }
        result = {"hidden_intents": sorted(hidden), "unfamiliar_messages": int((~known).sum())}
        for label, (probability, classes) in probabilities.items():
            confidence = probability.max(axis=1)
            correct = classes[probability.argmax(axis=1)] == truth
            result[label] = score(confidence, correct, known, target)
            if label == "Transformer":
                pooled[True].extend(confidence[known])
                pooled[False].extend(confidence[~known])
            logger.info("Round %d, %s: %s", number + 1, label, result[label])
        rounds.append(result)

    average = {
        label: {
            key: float(np.mean([r[label][key] for r in rounds]))
            for key in rounds[0][label]
        }
        for label in ("TF-IDF + logistic regression", "Transformer")
    }
    plot_unfamiliar(pooled[True], pooled[False], reports / "figures" / "unfamiliar.png")
    (reports / "unfamiliar.json").write_text(
        json.dumps({"average": average, "rounds": rounds}, indent=2), encoding="utf-8"
    )
    logger.info("Average: %s", json.dumps(average, indent=2))


if __name__ == "__main__":
    main()
