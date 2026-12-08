import numpy as np
import pytest

from triage.metrics import paired_difference

pytest.importorskip("torch")

from triage.transformer import learning_rate_factor  # noqa: E402


def test_learning_rate_rises_then_falls_to_zero():
    values = [learning_rate_factor(step, warmup=2, total=10) for step in range(11)]
    assert values[:3] == [0.5, 1.0, 1.0]
    assert values[-1] == 0.0
    assert values[2:] == sorted(values[2:], reverse=True)


def test_paired_difference_of_identical_models_is_zero():
    correct = np.array([True, False, True])
    result = paired_difference(correct, correct, seed=1)
    assert result == {"difference": 0.0, "interval_95": [0.0, 0.0]}
