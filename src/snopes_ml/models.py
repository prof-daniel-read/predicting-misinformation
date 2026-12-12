"""Model zoo. Every model is a Pipeline(features -> classifier) fitted on a DataFrame.

Class weights are balanced so the default decision rule (predict) behaves as if
true and false were equally likely, matching the 50/50 human-comparison set.
"""

from __future__ import annotations

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from . import SEED
from .features import build_features

MODEL_LABELS = {
    "dummy": "Majority class",
    "nb": "Naive Bayes",
    "svm": "Linear SVM",
    "logreg": "Logistic regression",
}


def make_model(name: str = "logreg", **feature_opts) -> Pipeline:
    if name == "dummy":
        clf = DummyClassifier(strategy="prior")
    elif name == "nb":
        clf = ComplementNB(alpha=0.3)
    elif name == "svm":
        clf = LinearSVC(C=0.1, class_weight="balanced", random_state=SEED)
    elif name == "logreg":
        clf = LogisticRegression(alpha=0.25, class_weight="balanced", max_iter=5000)
    else:
        raise ValueError(f"unknown model {name!r}")
    return Pipeline([("features", build_features(**feature_opts)), ("clf", clf)])


def score(model: Pipeline, X) -> np.ndarray:
    """Continuous score where higher = more likely TRUE (probability if available)."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except AttributeError:
            pass
    return model.decision_function(X)
