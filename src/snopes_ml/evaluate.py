"""Metrics, including signal-detection measures comparable to human data.

Signal = a TRUE claim. Hit = says TRUE to a TRUE claim; false alarm = says TRUE to
a FALSE claim. d' = z(H) - z(FA); c = -(z(H) + z(FA)) / 2 (c > 0 = leans "false").
Rates use the log-linear correction (Hautus, 1995) so d' stays finite.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

from . import SEED


def sdt(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n_sig = (y_true == 1).sum()
    n_noise = (y_true == 0).sum()
    hits = ((y_pred == 1) & (y_true == 1)).sum()
    fas = ((y_pred == 1) & (y_true == 0)).sum()
    h = (hits + 0.5) / (n_sig + 1)
    f = (fas + 0.5) / (n_noise + 1)
    zh, zf = norm.ppf(h), norm.ppf(f)
    return {"hit_rate": hits / n_sig, "fa_rate": fas / n_noise, "d_prime": zh - zf, "criterion_c": -(zh + zf) / 2}


def metrics(y_true, scores, y_pred) -> dict:
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    auc = roc_auc_score(y_true, scores) if np.unique(scores).size > 1 else 0.5
    out = {
        "n": len(y_true),
        "auc": auc,
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
    }
    out.update(sdt(y_true, y_pred))
    return out


def bootstrap_ci(y_true, scores, y_pred, n_boot: int = 2000, alpha: float = 0.05, seed: int = SEED) -> pd.DataFrame:
    """Percentile bootstrap CIs (stratified by label) for every metric."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    y_pred = np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    idx_pos, idx_neg = np.where(y_true == 1)[0], np.where(y_true == 0)[0]
    rows = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(idx_pos, idx_pos.size), rng.choice(idx_neg, idx_neg.size)])
        rows.append(metrics(y_true[i], scores[i], y_pred[i]))
    boot = pd.DataFrame(rows).drop(columns="n")
    point = metrics(y_true, scores, y_pred)
    return pd.DataFrame(
        {
            "estimate": {k: point[k] for k in boot.columns},
            "ci_low": boot.quantile(alpha / 2),
            "ci_high": boot.quantile(1 - alpha / 2),
        }
    )


def ci_row(prefix_cols: dict, ci: pd.DataFrame) -> dict:
    """Flatten a bootstrap CI table into one wide row (metric, metric_lo, metric_hi)."""
    row = dict(prefix_cols)
    for m, r in ci.iterrows():
        row[m] = r["estimate"]
        row[f"{m}_lo"] = r["ci_low"]
        row[f"{m}_hi"] = r["ci_high"]
    return row
