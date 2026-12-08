"""Confidence calibration and honest checks of the hand-off threshold."""

import numpy as np
from scipy.optimize import minimize_scalar

from triage.metrics import coverage_at_accuracy


def apply_temperature(probability: np.ndarray, temperature: float) -> np.ndarray:
    """Soften (above 1) or sharpen (below 1) probabilities. The predicted class is unchanged."""
    logits = np.log(np.clip(probability, 1e-12, None)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    scaled = np.exp(logits)
    return scaled / scaled.sum(axis=1, keepdims=True)


def fit_temperature(probability: np.ndarray, truth: np.ndarray) -> float:
    """The temperature with the lowest log loss. ``truth`` holds class positions."""

    def loss(log_temperature: float) -> float:
        scaled = apply_temperature(probability, float(np.exp(log_temperature)))
        return float(-np.log(np.clip(scaled[np.arange(len(truth)), truth], 1e-12, None)).mean())

    return float(np.exp(minimize_scalar(loss, bounds=(-4, 4), method="bounded").x))


def half_split_check(
    confidence: np.ndarray, correct: np.ndarray, target: float, seed: int, repeats: int = 500
) -> dict:
    """Choose the threshold on one random half and measure it on the other.

    This shows what to expect on new messages, unlike a threshold measured on the same
    messages it was picked from.
    """
    rng = np.random.default_rng(seed)
    half = len(correct) // 2
    shares, accuracies = [], []
    for _ in range(repeats):
        order = rng.permutation(len(correct))
        choose, measure = order[:half], order[half:]
        _, threshold = coverage_at_accuracy(confidence[choose], correct[choose], target)
        if threshold is None:
            shares.append(0.0)
            continue
        routed = confidence[measure] >= threshold
        shares.append(routed.mean())
        if routed.any():
            accuracies.append(correct[measure][routed].mean())

    def summary(values: list) -> dict:
        low, high = np.quantile(values, [0.05, 0.95])
        return {"mean": float(np.mean(values)), "range_90": [float(low), float(high)]}

    return {
        "share_routed": summary(shares),
        "accuracy_of_routed": summary(accuracies) if accuracies else None,
        "target_met_fraction": float(np.mean(np.array(accuracies) >= target))
        if accuracies
        else 0.0,
    }
