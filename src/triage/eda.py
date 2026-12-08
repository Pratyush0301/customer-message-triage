"""Exploration of the training messages."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.metrics.pairwise import cosine_similarity  # noqa: E402


def similar_intents(frame: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """Pairs of intents whose messages use the most similar words.

    Each intent is the average TF-IDF vector of its messages; pairs are ranked by cosine
    similarity. This shows shared wording, not how often a model confuses them.
    """
    matrix = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(
        frame["text"]
    )
    labels = frame["category"].to_numpy()
    names = sorted(set(labels))
    centres = np.vstack([np.asarray(matrix[labels == name].mean(axis=0)) for name in names])
    similarity = cosine_similarity(centres)
    first, second = np.triu_indices(len(names), k=1)
    order = np.argsort(similarity[first, second])[::-1][:top]
    return pd.DataFrame(
        {
            "intent_a": [names[i] for i in first[order]],
            "intent_b": [names[i] for i in second[order]],
            "similarity": similarity[first[order], second[order]].round(3),
        }
    )


def _save(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_intent_counts(frame: pd.DataFrame, path: Path) -> None:
    """Number of training messages for every intent, sorted."""
    counts = frame["category"].value_counts().to_numpy()
    figure, axis = plt.subplots(figsize=(9, 3.6))
    axis.bar(range(len(counts)), counts, color="#3b6ea5")
    axis.set(
        title="Training messages per intent",
        xlabel=f"{len(counts)} intents, most frequent first",
        ylabel="Messages",
        xticks=[],
    )
    _save(figure, path)


def plot_lengths(frame: pd.DataFrame, path: Path) -> None:
    """Distribution of message length in words."""
    words = frame["text"].str.split().str.len()
    figure, axis = plt.subplots(figsize=(7, 3.6))
    axis.hist(words, bins=range(0, int(words.max()) + 3, 2), color="#3b6ea5")
    axis.set(title="Message length", xlabel="Words", ylabel="Training messages")
    _save(figure, path)


def plot_accuracy_by_share(curves: dict, target: float, path: Path) -> None:
    """Accuracy of automatically routed messages as more of them are routed.

    The first 5% are left out, where a few messages make the line jump.
    """
    figure, axis = plt.subplots(figsize=(7.5, 4))
    for name, (share, accuracy) in curves.items():
        shown = share >= 0.05
        axis.plot(share[shown] * 100, accuracy[shown] * 100, label=name)
    axis.axhline(target * 100, color="grey", linestyle="--", label=f"Target {target:.0%}")
    axis.set(
        title="Routing the most confident messages first (validation)",
        xlabel="Messages routed automatically (%)",
        ylabel="Accuracy of routed messages (%)",
    )
    axis.legend()
    _save(figure, path)


def plot_reliability(curves: dict, path: Path) -> None:
    """Accuracy against confidence in ten groups; a calibrated model follows the diagonal.

    Groups with fewer than 20 messages are not drawn.
    """
    figure, axes = plt.subplots(1, len(curves), figsize=(10, 4.2), sharey=True)
    for axis, (name, variants) in zip(axes, curves.items(), strict=True):
        axis.plot([0, 1], [0, 1], color="grey", linestyle="--", label="Perfect")
        for label, (confidence, correct) in variants.items():
            group = np.minimum((confidence * 10).astype(int), 9)
            used = [g for g in range(10) if (group == g).sum() >= 20]
            axis.plot(
                [confidence[group == g].mean() for g in used],
                [correct[group == g].mean() for g in used],
                marker="o",
                label=label,
            )
        axis.set(title=name, xlabel="Confidence")
        axis.legend()
    axes[0].set_ylabel("Share correct")
    _save(figure, path)


def plot_unfamiliar(familiar: list, unfamiliar: list, path: Path) -> None:
    """Confidence for intents seen in training and for hidden ones."""
    figure, axis = plt.subplots(figsize=(7.5, 4))
    bins = np.linspace(0, 1, 21)
    for values, label in ((familiar, "Intent seen in training"), (unfamiliar, "Hidden intent")):
        axis.hist(values, bins=bins, density=True, alpha=0.6, label=label)
    axis.set(
        title="Transformer confidence on familiar and unfamiliar messages",
        xlabel="Confidence",
        ylabel="Density",
    )
    axis.legend()
    _save(figure, path)


def plot_similar_intents(pairs: pd.DataFrame, path: Path) -> None:
    """Bar chart of the most similar intent pairs."""
    names = [f"{a}  /  {b}" for a, b in zip(pairs["intent_a"], pairs["intent_b"], strict=True)]
    figure, axis = plt.subplots(figsize=(10, 4.5))
    axis.barh(names[::-1], pairs["similarity"][::-1], color="#3b6ea5")
    axis.set(title="Intents with the most similar wording", xlabel="Cosine similarity")
    _save(figure, path)
