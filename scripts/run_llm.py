"""Score the local LLM on validation, without and with similar examples in the prompt."""

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd
import torch

from triage.config import load_config
from triage.data import load_categories, load_messages
from triage.eda import plot_accuracy_by_share
from triage.llm import build_messages, classify, load, similar_examples
from triage.logging_utils import setup_logging
from triage.metrics import accuracy_by_share, evaluate, paired_difference
from triage.transformer import fetch_model

logger = logging.getLogger("run_llm")
MODES = {"no_examples": "LLM, no examples", "similar_examples": "LLM, 10 similar examples"}


def main() -> None:
    """Run both prompt styles. With --sample N, only time the first N messages."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, help="time this many messages and stop")
    args = parser.parse_args()
    config = load_config()
    setup_logging(config.paths["logs_dir"])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = config.llm
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processed, reports = config.paths["processed_dir"], config.paths["reports_dir"]
    train = load_messages(processed / "train.csv")
    valid = load_messages(processed / "valid.csv")
    if args.sample:
        valid = valid.head(args.sample)
    categories = sorted(load_categories(config.paths["raw_dir"] / "categories.json"))
    folder = fetch_model(
        settings["model"], settings["revision"], config.paths["models_dir"] / "hf"
    )
    model, tokenizer = load(folder, device)
    texts = valid["text"].tolist()
    examples = {
        "no_examples": [None] * len(texts),
        "similar_examples": similar_examples(train, texts, settings["examples"]),
    }
    truth = valid["category"].to_numpy()
    size = settings["batch_size"]
    results, outputs = {}, {}
    for mode in MODES:
        talks = [
            build_messages(t, categories, e) for t, e in zip(texts, examples[mode], strict=True)
        ]
        classify(model, tokenizer, talks[:1], categories, device)  # warm-up, not timed
        predicted, confidence = [], []
        begin = time.perf_counter()
        for first in range(0, len(talks), size):
            names, scores = classify(
                model, tokenizer, talks[first : first + size], categories, device
            )
            predicted += names
            confidence += scores.tolist()
            if first % (size * 25) == 0:
                logger.info("%s: %d of %d done", mode, first + len(names), len(talks))
        seconds = time.perf_counter() - begin
        single = []
        for talk in talks[:20]:  # one message at a time, as in live routing
            start = time.perf_counter()
            classify(model, tokenizer, [talk], categories, device)
            single.append(time.perf_counter() - start)
        outputs[mode] = (np.array(predicted), np.array(confidence))
        results[mode] = evaluate(
            truth, *outputs[mode], config.routing["target_accuracy"], config.seed
        )
        results[mode]["batch_minutes"] = seconds / 60
        results[mode]["milliseconds_per_message_gpu"] = float(np.median(single) * 1000)
        logger.info("%s: %s", mode, json.dumps(results[mode], indent=2))

    peak = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else None
    if args.sample:
        for mode, result in results.items():
            minutes = result["batch_minutes"] * 2000 / len(texts)
            logger.info("%s: about %.0f minutes for 2,000 messages", mode, minutes)
        logger.info("Peak GPU memory %s GB", peak)
        return

    transformer = pd.read_csv(processed / "valid_predictions_transformer.csv")
    base = pd.read_csv(processed / "valid_predictions_baseline.csv")
    curves = {}
    for name, frame in (("TF-IDF + logistic regression", base), ("Transformer", transformer)):
        hit = truth == frame["predicted"].to_numpy()
        curves[name] = accuracy_by_share(frame["confidence"].to_numpy(), hit)[:2]
    for mode, label in MODES.items():
        predicted, confidence = outputs[mode]
        pd.DataFrame({"predicted": predicted, "confidence": confidence}).to_csv(
            processed / f"valid_predictions_llm_{mode}.csv", index=False
        )
        curves[label] = accuracy_by_share(confidence, truth == predicted)[:2]
        results[mode]["accuracy_minus_transformer"] = paired_difference(
            truth == predicted, truth == transformer["predicted"].to_numpy(), config.seed
        )
    plot_accuracy_by_share(
        curves, config.routing["target_accuracy"], reports / "figures" / "accuracy_by_share.png"
    )
    output = {
        "model": settings["model"],
        "revision": folder.name,
        "settings": settings,
        "peak_gpu_gigabytes": peak,
        "results": results,
    }
    (reports / "llm.json").write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
