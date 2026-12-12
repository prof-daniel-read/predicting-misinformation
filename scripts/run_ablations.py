"""Variants of the logistic-regression model, scored on CV and on the held-out items.

  baseline       claim text only (the benchmark model)
  +year         adds year (true share drifts strongly over time)
  window_only    trains only on 2019-2026 claims (the human-study window)
  word_only      drops character n-grams

Output: results/ablations.csv
"""

import argparse

import pandas as pd

from snopes_ml import RESULTS_DIR
from snopes_ml.evaluate import bootstrap_ci, ci_row, metrics
from snopes_ml.experiment import cross_validate, fit_and_score, load_split
from snopes_ml.holdout import DEFAULT_HOLDOUT

VARIANTS = {
    "baseline": {},
    "+year": {"use_year": True},
    "window_only": {},
    "word_only": {"use_char": False},
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--holdout", default=DEFAULT_HOLDOUT)
    ap.add_argument("--decisions", nargs="*")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    train_all, holdout = load_split(args.holdout, args.decisions)
    rows = []
    for variant, opts in VARIANTS.items():
        train = train_all[train_all["year"] >= 2019].reset_index(drop=True) if variant == "window_only" else train_all
        oof = cross_validate(train, "logreg", **opts)
        cv = metrics(oof["label"], oof["score"], oof["pred"])
        _, preds = fit_and_score(train, holdout, "logreg", **opts)
        ci = bootstrap_ci(preds["label"], preds["score"], preds["pred"])
        row = ci_row({"variant": variant, "n_train": len(train), "cv_auc": cv["auc"], "cv_balanced_acc": cv["balanced_acc"]}, ci)
        rows.append(row)
        print(
            f"  {variant:<12} n={len(train):>5}  CV AUC {cv['auc']:.3f}  |  held-out AUC {row['auc']:.3f} "
            f"[{row['auc_lo']:.3f}, {row['auc_hi']:.3f}]  bal.acc {row['balanced_acc']:.3f}"
        )
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "ablations.csv", index=False)


if __name__ == "__main__":
    main()
