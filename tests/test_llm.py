import pandas as pd
import pytest

pytest.importorskip("torch")

from triage.llm import allowed_next, build_messages, build_trie, similar_examples  # noqa: E402

END = 0


def test_only_valid_names_can_be_completed():
    trie = build_trie([[1, 2, END], [1, 2, 3, END], [4, END]])
    assert sorted(allowed_next(trie, [], END)) == [1, 4]
    assert sorted(allowed_next(trie, [1, 2], END)) == [END, 3]
    assert allowed_next(trie, [4, END], END) == [END]


def test_closest_example_comes_last():
    train = pd.DataFrame(
        {"text": ["lost my card", "exchange rate today"], "category": ["card", "rate"]}
    )
    examples = similar_examples(train, ["I lost my card"], count=2)[0]
    assert examples[-1] == ("lost my card", "card")


def test_examples_appear_only_when_given():
    plain = build_messages("hi", ["a", "b"])[1]["content"]
    assert "Examples" not in plain
    assert "Category: a" in build_messages("hi", ["a"], [("x", "a")])[1]["content"]
