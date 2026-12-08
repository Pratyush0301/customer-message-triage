import pandas as pd

from triage.data import normalise
from triage.split import drop_conflicting, train_validation_split


def messages():
    rows = [(f"message {intent} {i}", intent) for intent in "abc" for i in range(20)]
    rows += [("Message a 0!", "a"), ("message b 1?", "b")]  # near-identical copies
    return pd.DataFrame(rows, columns=["text", "category"])


def test_copies_stay_on_one_side_and_every_intent_is_covered():
    train, valid = train_validation_split(messages(), 0.2, seed=1)
    assert not set(normalise(train["text"])) & set(normalise(valid["text"]))
    assert set(train["category"]) == set(valid["category"]) == {"a", "b", "c"}
    assert len(train) + len(valid) == len(messages())


def test_split_is_reproducible():
    first = train_validation_split(messages(), 0.2, seed=1)[1]
    pd.testing.assert_frame_equal(first, train_validation_split(messages(), 0.2, seed=1)[1])


def test_conflicting_labels_are_removed():
    frame = pd.DataFrame(
        [("Hi there", "a"), ("hi there!", "b"), ("other", "a")], columns=["text", "category"]
    )
    assert drop_conflicting(frame)["text"].tolist() == ["other"]
