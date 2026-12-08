"""Choose the TF-IDF settings inside the training part, then score on validation."""

import json
import logging
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

from triage.baseline import FEATURES, STRENGTHS, build
from triage.config import load_config
from triage.data import load_messages, normalise
from triage.eda import plot_accuracy_by_share
from triage.logging_utils import setup_logging
from triage.metrics import accuracy_by_share, evaluate

logger = logging.getLogger("run_baseline")


def main() -> None:
    """Cross-validate on train, fit once, and report validation results."""
    config = load_config()
    setup_logging(config.paths["logs_dir"])
    processed, reports = config.paths["processed_dir"], config.paths["reports_dir"]
    train = load_messages(processed / "train.csv")
    valid = load_messages(processed / "valid.csv")

    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=config.seed)
    search = []
    for features in FEATURES:
        for strength in STRENGTHS:
            scores = cross_val_score(
                build(features, strength),
                train["text"],
                train["category"],
                groups=normalise(train["text"]),
                cv=folds,
                scoring="f1_macro",
                n_jobs=-1,
            )
            search.append({"features": features, "C": strength, "macro_f1": scores.mean()})
            logger.info("%s C=%s: macro-F1 %.4f", features, strength, scores.mean())
    best = max(search, key=lambda row: row["macro_f1"])

    model = build(best["features"], best["C"]).fit(train["text"], train["category"])
    probability = model.predict_proba(valid["text"])
    predicted = model.classes_[probability.argmax(axis=1)]
    confidence = probability.max(axis=1)
    truth = valid["category"].to_numpy()
    result = evaluate(
        truth, predicted, confidence, config.routing["target_accuracy"], config.seed
    )

    timings = []
    for text in valid["text"].head(200):  # one message at a time, as in live routing
        start = time.perf_counter()
        model.predict_proba([text])
        timings.append(time.perf_counter() - start)
    result["milliseconds_per_message"] = float(np.median(timings) * 1000)

    wrong = pd.DataFrame({"true": truth, "predicted": predicted})[truth != predicted]
    result["most_common_mistakes"] = (
        wrong.value_counts().head(10).rename("count").reset_index().to_dict(orient="records")
    )

    pd.DataFrame({"predicted": predicted, "confidence": confidence}).to_csv(
        processed / "valid_predictions_baseline.csv", index=False
    )
    share, accuracy, _ = accuracy_by_share(confidence, truth == predicted)
    plot_accuracy_by_share(
        {"TF-IDF + logistic regression": (share, accuracy)},
        config.routing["target_accuracy"],
        reports / "figures" / "accuracy_by_share.png",
    )
    output = {"search": search, "chosen": best, "validation": result}
    (reports / "baseline.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    logger.info("%s", json.dumps(output["validation"], indent=2))


if __name__ == "__main__":
    main()
