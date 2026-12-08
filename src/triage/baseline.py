"""TF-IDF features with logistic regression."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline, make_union

FEATURES = ("words", "words_and_characters")
STRENGTHS = (1.0, 10.0, 50.0)  # inverse regularisation, C


def build(features: str, strength: float) -> Pipeline:
    """An unfitted pipeline. Character n-grams help with typos and word endings."""
    words = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    if features == "words":
        vectoriser = words
    elif features == "words_and_characters":
        characters = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        vectoriser = make_union(words, characters)
    else:
        raise ValueError(f"Unknown features: {features}")
    return make_pipeline(vectoriser, LogisticRegression(C=strength, max_iter=2000))
