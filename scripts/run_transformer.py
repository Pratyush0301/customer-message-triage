"""Train the small transformer with three seeds and score it on validation."""

import json
import logging
import time

import numpy as np
import pandas as pd
import torch
import transformers

from triage.config import load_config
from triage.data import load_categories, load_messages
from triage.eda import plot_accuracy_by_share
from triage.logging_utils import setup_logging
from triage.metrics import accuracy_by_share, evaluate, paired_difference
from triage.transformer import fetch_model, predict_proba, train

logger = logging.getLogger("run_transformer")


def median_milliseconds(model, tokenizer, texts, max_length: int, device: str) -> float:
    """Time single messages, as in live routing."""
    model.to(device)
    timings = []
    predict_proba(model, tokenizer, texts[:1], max_length, device)  # warm-up, not timed
    for text in texts:
        start = time.perf_counter()
        predict_proba(model, tokenizer, [text], max_length, device)
        timings.append(time.perf_counter() - start)
    return float(np.median(timings) * 1000)


def main() -> None:
    """Fit on the training part only and report validation results."""
    config = load_config()
    setup_logging(config.paths["logs_dir"])
    settings = config.transformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processed, reports = config.paths["processed_dir"], config.paths["reports_dir"]
    train_set = load_messages(processed / "train.csv")
    valid = load_messages(processed / "valid.csv")
    names = np.array(sorted(load_categories(config.paths["raw_dir"] / "categories.json")))
    index = {name: i for i, name in enumerate(names)}
    labels = train_set["category"].map(index).to_numpy()
    truth = valid["category"].to_numpy()
    folder = fetch_model(
        settings["model"], settings["revision"], config.paths["models_dir"] / "hf"
    )
    logger.info("Model revision %s on %s", folder.name, device)

    target = config.routing["target_accuracy"]
    runs, first = [], None
    for offset in range(settings["runs"]):
        seed = config.seed + offset
        start = time.perf_counter()
        model, tokenizer = train(
            folder, train_set["text"].tolist(), labels, len(names), settings, seed, device
        )
        minutes = (time.perf_counter() - start) / 60
        probability = predict_proba(
            model, tokenizer, valid["text"].tolist(), settings["max_length"], device
        )
        result = evaluate(
            truth,
            names[probability.argmax(axis=1)],
            probability.max(axis=1),
            target,
            config.seed,
        )
        runs.append({"seed": seed, "training_minutes": minutes, **result})
        logger.info("Seed %d: accuracy %.4f", seed, result["accuracy"])
        if first is None:  # the first seed is the model carried forward
            first = probability
            model.save_pretrained(config.paths["models_dir"] / "transformer")
            tokenizer.save_pretrained(config.paths["models_dir"] / "transformer")
            sample = valid["text"].head(200).tolist()
            speed = {
                "milliseconds_per_message_gpu": median_milliseconds(
                    model, tokenizer, sample, settings["max_length"], device
                ),
                "milliseconds_per_message_cpu": median_milliseconds(
                    model, tokenizer, sample, settings["max_length"], "cpu"
                ),
                "parameters_millions": sum(p.numel() for p in model.parameters()) / 1e6,
            }

    predicted, confidence = names[first.argmax(axis=1)], first.max(axis=1)
    np.save(processed / "valid_probabilities_transformer.npy", first)
    pd.DataFrame({"predicted": predicted, "confidence": confidence}).to_csv(
        processed / "valid_predictions_transformer.csv", index=False
    )
    base = pd.read_csv(processed / "valid_predictions_baseline.csv")
    correct, base_correct = truth == predicted, truth == base["predicted"].to_numpy()
    difference = paired_difference(correct, base_correct, config.seed)

    curves = {}
    for name, hit, score in (
        ("TF-IDF + logistic regression", base_correct, base["confidence"].to_numpy()),
        ("Fine-tuned transformer", correct, confidence),
    ):
        curves[name] = accuracy_by_share(score, hit)[:2]
    plot_accuracy_by_share(curves, target, reports / "figures" / "accuracy_by_share.png")

    wrong = pd.DataFrame({"true": truth, "predicted": predicted})[~correct]
    output = {
        "model": settings["model"],
        "revision": folder.name,
        "settings": settings,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "runs": runs,
        "speed": speed,
        "accuracy_minus_baseline": difference,
        "most_common_mistakes": (
            wrong.value_counts().head(10).rename("count").reset_index().to_dict(orient="records")
        ),
    }
    (reports / "transformer.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    logger.info("%s", json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
