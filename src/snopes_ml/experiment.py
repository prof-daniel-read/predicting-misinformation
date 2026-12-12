"""Shared experiment loops: grouped stratified CV and fit-then-score on the held-out set."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import SEED
from .data import load_pool, split_train_holdout
from .holdout import DEFAULT_HOLDOUT, load_holdout
from .models import make_model, score


def load_split(holdout_path=DEFAULT_HOLDOUT, decisions=None):
    pool = load_pool()
    hold_items = load_holdout(holdout_path, decisions)
    return split_train_holdout(pool, hold_items["url"])


def cross_validate(train: pd.DataFrame, model_name: str, n_splits: int = 5, **feature_opts) -> pd.DataFrame:
    """Out-of-fold scores for every training row.

    StratifiedGroupKFold keeps near-duplicate claims (same `group`) in the same fold.
    """
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    parts = []
    for fold, (tr, te) in enumerate(cv.split(train, train["label"], train["group"])):
        model = make_model(model_name, **feature_opts).fit(train.iloc[tr], train["label"].iloc[tr])
        test = train.iloc[te]
        parts.append(
            pd.DataFrame(
                {
                    "url": test["url"].values,
                    "year": test["year"].values,
                    "label": test["label"].values,
                    "fold": fold,
                    "score": score(model, test),
                    "pred": model.predict(test),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def fit_and_score(train: pd.DataFrame, holdout: pd.DataFrame, model_name: str, **feature_opts):
    """Fit on all training rows; return (fitted model, held-out predictions)."""
    model = make_model(model_name, **feature_opts).fit(train, train["label"])
    preds = pd.DataFrame(
        {
            "url": holdout["url"].values,
            "year": holdout["year"].values,
            "claim": holdout["claim"].values,
            "rating": holdout["rating"].values,
            "label": holdout["label"].values,
            "score": score(model, holdout),
            "pred": model.predict(holdout),
        }
    )
    return model, preds
