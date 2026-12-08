import numpy as np
import pytest

from triage.baseline import build
from triage.metrics import (
    coverage_at_accuracy,
    expected_calibration_error,
    score_at_thresholds,
)


def test_coverage_stops_where_accuracy_drops_below_target():
    confidence = np.array([0.9, 0.8, 0.7, 0.6])
    correct = np.array([True, True, False, False])
    share, threshold = coverage_at_accuracy(confidence, correct, 0.95)
    assert share == 0.5
    assert threshold == 0.8


def test_tied_confidence_is_not_split():
    confidence = np.array([0.9, 0.9])
    correct = np.array([True, False])
    assert coverage_at_accuracy(confidence, correct, 0.95) == (0.0, None)


def test_calibration_error_of_known_case():
    confidence = np.full(10, 0.8)
    correct = np.array([True] * 6 + [False] * 4)
    assert expected_calibration_error(confidence, correct) == pytest.approx(0.2)


def test_fixed_threshold_is_applied_as_given():
    truth = np.array(["a", "a", "b", "b"])
    predicted = np.array(["a", "b", "b", "b"])
    confidence = np.array([0.9, 0.8, 0.7, 0.2])
    result = score_at_thresholds(truth, predicted, confidence, {0.95: 0.7}, seed=1)
    routed = result["thresholds"]["aim_95%"]
    assert routed["share_routed"] == 0.75
    assert routed["accuracy_of_routed"] == pytest.approx(2 / 3)


def test_unknown_features_are_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        build("images", 1.0)
