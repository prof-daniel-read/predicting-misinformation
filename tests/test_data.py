import pandas as pd
import pytest

from snopes_ml import DATA_DIR
from snopes_ml.data import clean_text, load_pool, split_train_holdout
from snopes_ml.features import build_features
from snopes_ml.holdout import load_holdout


@pytest.fixture(scope="module")
def pool():
    return load_pool(keyed_only=False)


@pytest.fixture(scope="module")
def split():
    return split_train_holdout(load_pool(), load_holdout()["url"])


def test_counts_match_headline_numbers(pool):
    hn = pd.read_csv(DATA_DIR / "headline_numbers.csv").set_index("quantity")["value"]
    assert len(pool) == hn["fact_checks_total"]
    assert (pool["label"] == 1).sum() == hn["fact_checks_keyed_true"]
    assert (pool["label"] == 0).sum() == hn["fact_checks_keyed_false"]


def test_label_mapping(pool):
    by_rating = pool.dropna(subset=["label"]).groupby("rating_norm")["label"].agg(["min", "max"])
    assert (by_rating["min"] == by_rating["max"]).all(), "a rating maps to both labels"
    assert by_rating.loc["true", "min"] == 1
    assert by_rating.loc["false", "min"] == 0
    assert by_rating.loc["miscaptioned", "min"] == 0
    assert pool.loc[pool["rating_norm"] == "mixture", "label"].isna().all()


def test_holdout_is_402_balanced(split):
    _, hold = split
    assert len(hold) == 402
    assert hold["label"].sum() == 201


def test_no_holdout_leak_into_train(split):
    train, hold = split
    assert not set(train["url"]) & set(hold["url"])
    assert not set(train["group"]) & set(hold["group"]), "near-duplicate of a held-out item in training"


def test_title_never_loaded(split):
    # The Snopes headline reveals the verdict; it must not exist in train or test frames.
    for frame in split:
        assert "title" not in frame.columns


def test_features_use_only_claim_and_year():
    for opts in ({}, {"use_year": True}, {"use_char": False}):
        ct = build_features(**opts)
        used = {c for _, _, cols in ct.transformers for c in ([cols] if isinstance(cols, str) else cols)}
        assert used <= {"claim", "year"}


def test_clean_text():
    assert clean_text("<U+201C>hi<U+201D>  there") == '"hi" there'
