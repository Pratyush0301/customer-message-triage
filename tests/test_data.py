import pandas as pd
import pytest

from triage.data import DataError, check_data, load_messages, verify_checksum


def frame(*rows):
    return pd.DataFrame(rows, columns=["text", "category"])


def test_checks_find_repeats_conflicts_and_overlap():
    train = frame(("Lost my card!", "a"), ("lost my  card", "b"), ("hello", "a"))
    test = frame(("Hello?", "a"), ("something new", "b"))
    report = check_data(train, test, ["a", "b"])
    assert report["train_repeated_messages"] == 1
    assert report["train_messages_with_two_labels"] == 1
    assert report["test_messages_also_in_train"] == 1


def test_unknown_category_is_rejected():
    with pytest.raises(DataError, match="unknown"):
        check_data(frame(("hi", "z")), frame(("hi", "a")), ["a"])


def test_wrong_columns_are_rejected(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("message,label\nhi,a\n", encoding="utf-8")
    with pytest.raises(DataError, match="columns"):
        load_messages(path)


def test_checksum_mismatch_is_rejected(tmp_path):
    path = tmp_path / "x"
    path.write_bytes(b"abc")
    with pytest.raises(DataError, match="mismatch"):
        verify_checksum(path, "0" * 64)
