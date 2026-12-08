"""Classify intents with a local LLM that may only answer with a known intent name."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer

INSTRUCTION = (
    "You route messages from bank customers. Reply with exactly one category name from this "
    "list and nothing else.\n\nCategories:\n"
)


def similar_examples(
    train: pd.DataFrame, texts: list[str], count: int
) -> list[list[tuple[str, str]]]:
    """For each message, the most similar training messages, the closest one last."""
    vectoriser = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    known = vectoriser.fit_transform(train["text"])
    similarity = (vectoriser.transform(texts) @ known.T).toarray()
    pairs = list(zip(train["text"], train["category"], strict=True))
    return [
        [pairs[i] for i in np.argsort(row, kind="stable")[-count:]] for row in similarity
    ]


def build_messages(
    text: str, categories: list[str], examples: list[tuple[str, str]] | None = None
) -> list[dict]:
    """Chat messages for one customer message."""
    question = ""
    if examples:
        shown = "\n".join(f"Message: {t}\nCategory: {c}" for t, c in examples)
        question = f"Examples of similar messages:\n{shown}\n\n"
    question += f"Message: {text}\nCategory:"
    return [
        {"role": "system", "content": INSTRUCTION + "\n".join(categories)},
        {"role": "user", "content": question},
    ]


def build_trie(sequences: list[list[int]]) -> dict:
    """Nested dictionary of the token sequences that are valid answers."""
    trie: dict = {}
    for sequence in sequences:
        node = trie
        for token in sequence:
            node = node.setdefault(token, {})
    return trie


def allowed_next(trie: dict, generated: list[int], end: int) -> list[int]:
    """Tokens that keep the answer on a valid name; only ``end`` once it is complete."""
    node = trie
    for token in generated:
        if token not in node:
            return [end]
        node = node[token]
    return list(node) or [end]


def load(folder: Path, device: str):
    """Load the tokenizer and the text part of the model."""
    tokenizer = AutoTokenizer.from_pretrained(folder, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16)
    return model.to(device).eval(), tokenizer


@torch.inference_mode()
def classify(
    model, tokenizer, conversations: list[list[dict]], categories: list[str], device: str
) -> tuple[list[str], np.ndarray]:
    """One intent and its probability per conversation, decoded greedily.

    At every step the probabilities are renormalised over the tokens that can still lead to a
    valid name, so the product is the model's probability of that name among the valid ones.
    """
    end = tokenizer.eos_token_id
    answers = {
        name: tokenizer.encode(name, add_special_tokens=False) + [end] for name in categories
    }
    trie = build_trie(list(answers.values()))
    prompts = [
        tokenizer.apply_chat_template(
            c, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for c in conversations
    ]
    batch = tokenizer(
        prompts, return_tensors="pt", padding=True, add_special_tokens=False
    ).to(device)
    start = batch["input_ids"].shape[1]
    output = model.generate(
        **batch,
        max_new_tokens=max(len(a) for a in answers.values()),
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        eos_token_id=end,
        pad_token_id=end,
        prefix_allowed_tokens_fn=lambda _, ids: allowed_next(trie, ids[start:].tolist(), end),
        return_dict_in_generate=True,
        output_scores=True,
    )
    names = {tuple(sequence): name for name, sequence in answers.items()}
    new_tokens = output.sequences[:, start:]
    logs = torch.stack(
        [score.float().log_softmax(dim=-1) for score in output.scores], dim=1
    )
    predicted, confidence = [], []
    for row, tokens in enumerate(new_tokens.tolist()):
        length = tokens.index(end) + 1
        predicted.append(names[tuple(tokens[:length])])
        chosen = logs[row, torch.arange(length), new_tokens[row, :length]]
        confidence.append(float(chosen.sum().exp()))
    return predicted, np.array(confidence)
