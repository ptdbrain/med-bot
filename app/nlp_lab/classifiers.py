from __future__ import annotations

from typing import Any


def build_classifier(name: str, seed: int = 42) -> Any:
    try:
        from sklearn.dummy import DummyClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.svm import LinearSVC
    except ImportError as exc:
        raise RuntimeError("Install requirements-nlp.txt") from exc
    name = name.lower()
    if name == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if name == "multinomial_nb":
        return MultinomialNB()
    if name == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=seed, class_weight="balanced")
    if name == "linear_svm":
        return LinearSVC(class_weight="balanced", random_state=seed)
    raise ValueError(f"Unknown classifier: {name}")


def build_text_pipeline(
    classifier: str = "logistic_regression", analyzer: str = "word", ngram_range=(1, 2), seed: int = 42
):
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import Pipeline
    except ImportError as exc:
        raise RuntimeError("Install requirements-nlp.txt") from exc
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range)),
            ("classifier", build_classifier(classifier, seed)),
        ]
    )
