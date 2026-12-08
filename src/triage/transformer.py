"""Fine-tune a small transformer for intent classification."""

import logging
import random
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)
MODEL_FILES = ["*.json", "*.safetensors", "*.jinja", "merges.txt", "vocab*"]


def fetch_model(name: str, revision: str, cache_dir: Path) -> Path:
    """Download the pretrained files once and return their folder."""
    return Path(
        snapshot_download(
            name, revision=revision, cache_dir=cache_dir, allow_patterns=MODEL_FILES
        )
    )


def learning_rate_factor(step: int, warmup: int, total: int) -> float:
    """Rise linearly during warm-up, then fall linearly to zero."""
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


def _batch(tokenizer, texts: list[str], max_length: int, device: str):
    return tokenizer(
        texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
    ).to(device)


def train(
    folder: Path,
    texts: list[str],
    labels: np.ndarray,
    n_classes: int,
    settings: dict,
    seed: int,
    device: str,
):
    """Return the fitted model and tokenizer. Settings are fixed in advance."""
    random.seed(seed)
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForSequenceClassification.from_pretrained(folder, num_labels=n_classes)
    model.to(device).train()

    size = settings["batch_size"]
    total = settings["epochs"] * int(np.ceil(len(texts) / size))
    warmup = max(1, int(total * settings["warmup_fraction"]))
    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
    )
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda step: learning_rate_factor(step, warmup, total)
    )
    use_half = device == "cuda"
    scaler = torch.amp.GradScaler(device, enabled=use_half)
    order = list(range(len(texts)))
    for epoch in range(settings["epochs"]):
        random.shuffle(order)
        losses = []
        for start in range(0, len(order), size):
            rows = order[start : start + size]
            batch = _batch(tokenizer, [texts[i] for i in rows], settings["max_length"], device)
            target = torch.as_tensor(labels[rows], dtype=torch.long, device=device)
            with torch.autocast(device, dtype=torch.float16, enabled=use_half):
                loss = model(**batch, labels=target).loss
            optimiser.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            losses.append(loss.item())
        logger.info("Epoch %d: mean loss %.3f", epoch + 1, np.mean(losses))
    return model.eval(), tokenizer


@torch.inference_mode()
def predict_proba(
    model, tokenizer, texts: list[str], max_length: int, device: str, batch_size: int = 64
) -> np.ndarray:
    """Class probabilities, one row per message."""
    rows = []
    for start in range(0, len(texts), batch_size):
        batch = _batch(tokenizer, texts[start : start + batch_size], max_length, device)
        rows.append(model(**batch).logits.float().softmax(dim=-1).cpu().numpy())
    return np.vstack(rows)
