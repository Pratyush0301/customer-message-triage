"""Temperature scaling and a held-out check of the hand-off threshold, on validation."""

import json
import logging

import numpy as np
from sklearn.model_selection import StratifiedKFold

from triage.baseline import build
from triage.config import load_config
from triage.data import load_categories, load_messages
from triage.eda import plot_reliability
from triage.handoff import apply_temperature, fit_temperature, half_split_check
from triage.logging_utils import setup_logging
from triage.metrics import coverage_at_accuracy, expected_calibration_error

logger = logging.getLogger("run_calibration")


def main() -> None:
    """Fit temperature on one half, score on the other, both ways round."""
    config = load_config()
    setup_logging(config.paths["logs_dir"])
    processed, reports = config.paths["processed_dir"], config.paths["reports_dir"]
    train = load_messages(processed / "train.csv")
    valid = load_messages(processed / "valid.csv")
    names = np.array(sorted(load_categories(config.paths["raw_dir"] / "categories.json")))
    truth = np.searchsorted(names, valid["category"].to_numpy())

    chosen = json.loads((reports / "baseline.json").read_text(encoding="utf-8"))["chosen"]
    baseline = build(chosen["features"], chosen["C"]).fit(train["text"], train["category"])
    if list(baseline.classes_) != list(names):
        raise ValueError("Class order differs between the models")
    models = {
        "TF-IDF + logistic regression": baseline.predict_proba(valid["text"]),
        "Transformer": np.load(processed / "valid_probabilities_transformer.npy"),
    }

    target = config.routing["target_accuracy"]
    folds = list(
        StratifiedKFold(2, shuffle=True, random_state=config.seed).split(truth, truth)
    )
    results, curves = {}, {}
    for name, probability in models.items():
        scaled = np.empty_like(probability, dtype=float)
        for fit_rows, score_rows in folds:
            temperature = fit_temperature(probability[fit_rows], truth[fit_rows])
            scaled[score_rows] = apply_temperature(probability[score_rows], temperature)
        correct = probability.argmax(axis=1) == truth
        results[name] = {"temperature_from_all_validation": fit_temperature(probability, truth)}
        for label, values in (("raw", probability), ("scaled", scaled)):
            confidence = values.max(axis=1)
            share, threshold = coverage_at_accuracy(confidence, correct, target)
            results[name][label] = {
                "mean_confidence": float(confidence.mean()),
                "calibration_error": expected_calibration_error(confidence, correct),
                "share_routed_same_messages": share,
                "threshold": threshold,
                "held_out_check": half_split_check(confidence, correct, target, config.seed),
            }
        curves[name] = {
            "raw": (probability.max(axis=1), correct),
            "after temperature scaling": (scaled.max(axis=1), correct),
        }

    plot_reliability(curves, reports / "figures" / "reliability.png")
    (reports / "calibration.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("%s", json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
