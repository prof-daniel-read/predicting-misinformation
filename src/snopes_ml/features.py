"""Feature extraction: TF-IDF over the claim text, plus optional extras for ablations.

Only the claim text (and optionally year) is ever used. The Snopes headline is
removed at load time (see data.load_pool) because it reveals the verdict.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder


def word_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w[\w']*\b",
    )


def char_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_df=0.9,
        sublinear_tf=True,
    )


def build_features(use_year: bool = False, use_char: bool = True) -> ColumnTransformer:
    """ColumnTransformer that expects a DataFrame with `claim` (and `year` if used)."""
    parts = [("claim_word", word_vectorizer(), "claim")]
    if use_char:
        parts.append(("claim_char", char_vectorizer(), "claim"))
    if use_year:
        parts.append(("year", OneHotEncoder(handle_unknown="ignore"), ["year"]))
    return ColumnTransformer(parts, remainder="drop", sparse_threshold=1.0)
