"""Which n-grams push the logistic-regression model toward TRUE or FALSE."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


def coefficient_table(model: Pipeline) -> pd.DataFrame:
    """All features with their LR coefficient (positive = evidence for TRUE)."""
    feats = model.named_steps["features"]
    clf = model.named_steps["clf"]
    names = feats.get_feature_names_out()
    coefs = np.ravel(clf.coef_)
    df = pd.DataFrame({"feature": names, "coef": coefs})
    df["block"] = df["feature"].str.split("__").str[0]
    df["term"] = df["feature"].str.split("__", n=1).str[1]
    return df


def top_terms(model: Pipeline, n: int = 20, block: str = "claim_word") -> pd.DataFrame:
    """Top-n TRUE and top-n FALSE terms from one feature block (word n-grams by default,
    since they're easier to read than character n-grams)."""
    df = coefficient_table(model)
    df = df[df["block"] == block]
    top_true = df.nlargest(n, "coef").assign(direction="TRUE")
    top_false = df.nsmallest(n, "coef").assign(direction="FALSE")
    return pd.concat([top_true, top_false], ignore_index=True)[["term", "coef", "direction"]]
