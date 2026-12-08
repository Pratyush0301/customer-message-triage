"""Score the fixed plan on the publisher's test file. Meant to run once.

Plan, fixed beforehand: the saved transformer (first seed) and the TF-IDF benchmark, both
fitted on the training part only; raw confidence; hand-off thresholds taken from validation,
aiming at 96% (main) and 95% (for comparison); results also without messages that appear in
the training file.
"""

import argparse
import json
import logging

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from triage.baseline import build
from triage.config import load_config
from triage.data import load_categories, load_messages, normalise
from triage.logging_utils import setup_logging
from triage.metrics import coverage_at_accuracy, paired_difference, score_at_thresholds
from triage.transformer import predict_proba

logger = logging.getLogger("run_test")
AIMS = (0.96, 0.95)


def main() -> None:
    """Refuse a second run, set thresholds on validation, then score the test file."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="run although already used")
    args = parser.parse_args()
    config = load_config()
    setup_logging(config.paths["logs_dir"])
    reports, processed = config.paths["reports_dir"], config.paths["processed_dir"]
    marker = reports / ".test_set_used"
    if marker.exists() and not args.force:
        raise SystemExit("The test set was already used. Results are in reports/test.json.")

    train = load_messages(processed / "train.csv")
    valid = load_messages(processed / "valid.csv")
    names = np.array(sorted(load_categories(config.paths["raw_dir"] / "categories.json")))
    chosen = json.loads((reports / "baseline.json").read_text(encoding="utf-8"))["chosen"]
    baseline = build(chosen["features"], chosen["C"]).fit(train["text"], train["category"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    folder = config.paths["models_dir"] / "transformer"
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForSequenceClassification.from_pretrained(folder).to(device).eval()
    length = config.transformer["max_length"]

    def transformer(texts):
        return predict_proba(model, tokenizer, texts.tolist(), length, device)

    saved = np.load(processed / "valid_probabilities_transformer.npy")
    if not np.allclose(transformer(valid["text"]), saved, atol=0.01):
        raise SystemExit("The saved model does not reproduce its validation scores.")

    models = {"TF-IDF + logistic regression": baseline.predict_proba, "Transformer": transformer}
    thresholds = {}
    truth = valid["category"].to_numpy()
    for label, predict in models.items():
        probability = predict(valid["text"])
        correct = names[probability.argmax(axis=1)] == truth
        thresholds[label] = {
            aim: coverage_at_accuracy(probability.max(axis=1), correct, aim)[1] for aim in AIMS
        }

    test = load_messages(config.paths["raw_dir"] / "test.csv")  # first modelling use
    full_train = load_messages(config.paths["raw_dir"] / "train.csv")
    overlap = normalise(test["text"]).isin(set(normalise(full_train["text"]))).to_numpy()
    truth = test["category"].to_numpy()
    results, hits, routed = {}, {}, {}
    for label, predict in models.items():
        probability = predict(test["text"])
        predicted = names[probability.argmax(axis=1)]
        confidence = probability.max(axis=1)
        results[label] = {
            "all": score_at_thresholds(
                truth, predicted, confidence, thresholds[label], config.seed
            ),
            "without_overlap": score_at_thresholds(
                truth[~overlap],
                predicted[~overlap],
                confidence[~overlap],
                thresholds[label],
                config.seed,
            ),
        }
        hits[label] = predicted == truth
        routed[label] = confidence >= thresholds[label][AIMS[0]]

    new, old = "Transformer", "TF-IDF + logistic regression"
    output = {
        "test_messages": len(test),
        "overlapping_messages": int(overlap.sum()),
        "models": results,
        "transformer_minus_benchmark": {
            "accuracy": paired_difference(hits[new], hits[old], config.seed),
            "share_routed_main_threshold": paired_difference(
                routed[new], routed[old], config.seed
            ),
        },
    }
    (reports / "test.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    marker.write_text("The test set has been used.\n", encoding="utf-8")
    logger.info("%s", json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
