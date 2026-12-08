import numpy as np

from triage.handoff import apply_temperature, fit_temperature, half_split_check


def test_temperature_keeps_the_winner_and_changes_confidence():
    probability = np.array([[0.7, 0.2, 0.1]])
    softer = apply_temperature(probability, 2.0)
    assert softer.argmax() == 0
    assert softer.max() < 0.7 < apply_temperature(probability, 0.5).max()
    np.testing.assert_allclose(apply_temperature(probability, 1.0), probability)


def test_over_confident_probabilities_get_a_temperature_above_one():
    probability = np.tile([0.99, 0.01], (100, 1))
    truth = np.array([0] * 70 + [1] * 30)
    assert fit_temperature(probability, truth) > 1


def test_perfect_model_routes_almost_everything_on_new_messages():
    confidence = np.linspace(0.5, 1.0, 200)
    result = half_split_check(confidence, np.ones(200, bool), 0.95, seed=1, repeats=50)
    assert result["share_routed"]["mean"] > 0.97
    assert result["target_met_fraction"] == 1.0
