"""Classification, calibration and automatic-routing measures."""

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def expected_calibration_error(
    confidence: np.ndarray, correct: np.ndarray, bins: int = 10
) -> float:
    """Average gap between confidence and accuracy over equal-width confidence bins."""
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    error = 0.0
    for value in np.unique(index):
        inside = index == value
        error += inside.mean() * abs(correct[inside].mean() - confidence[inside].mean())
    return float(error)


def accuracy_by_share(confidence: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, ...]:
    """Share routed, accuracy and threshold when routing the most confident messages first.

    Only cut points between different confidence values are returned, because a threshold
    cannot separate tied messages.
    """
    order = np.argsort(-confidence, kind="stable")
    ranked, hits = confidence[order], correct[order].astype(float)
    count = np.arange(1, len(ranked) + 1)
    cut = np.append(ranked[:-1] != ranked[1:], True)
    return count[cut] / len(ranked), (np.cumsum(hits) / count)[cut], ranked[cut]


def coverage_at_accuracy(
    confidence: np.ndarray, correct: np.ndarray, target: float
) -> tuple[float, float | None]:
    """Largest share that can be routed at ``target`` accuracy, and its threshold."""
    share, accuracy, threshold = accuracy_by_share(confidence, correct)
    good = np.flatnonzero(accuracy >= target)
    if len(good) == 0:
        return 0.0, None
    return float(share[good[-1]]), float(threshold[good[-1]])


def bootstrap_accuracy(correct: np.ndarray, seed: int, draws: int = 2000) -> list[float]:
    """95% interval for accuracy from resampling messages."""
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, len(correct), size=(draws, len(correct)))
    return np.quantile(correct[rows].mean(axis=1), [0.025, 0.975]).tolist()


def score_at_thresholds(
    truth: np.ndarray,
    predicted: np.ndarray,
    confidence: np.ndarray,
    thresholds: dict[float, float],
    seed: int,
) -> dict:
    """Scores with hand-off thresholds that were fixed on other messages."""
    correct = np.asarray(truth) == np.asarray(predicted)
    result = {
        "messages": len(correct),
        "accuracy": float(correct.mean()),
        "accuracy_95_interval": bootstrap_accuracy(correct, seed),
        "macro_f1": float(f1_score(truth, predicted, average="macro")),
        "calibration_error": expected_calibration_error(confidence, correct),
        "thresholds": {},
    }
    for aim, threshold in thresholds.items():
        routed = confidence >= threshold
        result["thresholds"][f"aim_{aim:.0%}"] = {
            "threshold": float(threshold),
            "share_routed": float(routed.mean()),
            "accuracy_of_routed": float(correct[routed].mean()),
            "accuracy_of_routed_95_interval": bootstrap_accuracy(correct[routed], seed),
        }
    return result


def paired_difference(
    correct: np.ndarray, other: np.ndarray, seed: int, draws: int = 2000
) -> dict:
    """Accuracy difference on the same messages, with a 95% bootstrap interval."""
    gap = correct.astype(float) - other.astype(float)
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, len(gap), size=(draws, len(gap)))
    low, high = np.quantile(gap[rows].mean(axis=1), [0.025, 0.975])
    return {"difference": float(gap.mean()), "interval_95": [float(low), float(high)]}


def evaluate(
    truth: np.ndarray, predicted: np.ndarray, confidence: np.ndarray, target: float, seed: int
) -> dict:
    """All validation measures for one model."""
    correct = np.asarray(truth) == np.asarray(predicted)
    share, threshold = coverage_at_accuracy(confidence, correct, target)
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "accuracy_95_interval": bootstrap_accuracy(correct, seed),
        "macro_f1": float(f1_score(truth, predicted, average="macro")),
        "mean_confidence": float(confidence.mean()),
        "calibration_error": expected_calibration_error(confidence, correct),
        "target_accuracy": target,
        "share_routed_at_target": share,
        "threshold": threshold,
    }
