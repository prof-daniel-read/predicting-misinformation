"""5-fold grouped stratified CV on the training pool (held-out items excluded).

Outputs:
  results/cv_oof.csv       out-of-fold scores for every model
  results/cv_metrics.csv   metrics per model and fold
  results/cv_by_era.csv    logistic-regression metrics per era (drift diagnostic)
"""

import argparse

import pandas as pd

from snopes_ml import RESULTS_DIR
from snopes_ml.evaluate import metrics
from snopes_ml.experiment import cross_validate, load_split
from snopes_ml.holdout import DEFAULT_HOLDOUT
from snopes_ml.models import MODEL_LABELS

ERAS = [(1995, 2014, "1995-2014"), (2015, 2018, "2015-2018"), (2019, 2022, "2019-2022"), (2023, 2026, "2023-2026")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--holdout", default=DEFAULT_HOLDOUT, help="CSV with a url column of items to exclude")
    ap.add_argument("--decisions", nargs="*", help="keep only these screening decisions, e.g. in")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    train, holdout = load_split(args.holdout, args.decisions)
    print(f"training pool: {len(train)} claims ({train['label'].mean():.1%} true); held out: {len(holdout)}")

    oof_all, rows = [], []
    for name in MODEL_LABELS:
        oof = cross_validate(train, name).assign(model=name)
        oof_all.append(oof)
        for fold, g in oof.groupby("fold"):
            rows.append({"model": name, "fold": fold, **metrics(g["label"], g["score"], g["pred"])})
        m = metrics(oof["label"], oof["score"], oof["pred"])
        print(f"  {MODEL_LABELS[name]:<22} AUC {m['auc']:.3f}  bal.acc {m['balanced_acc']:.3f}  d' {m['d_prime']:.2f}")

    oof_all = pd.concat(oof_all, ignore_index=True)
    oof_all.to_csv(RESULTS_DIR / "cv_oof.csv", index=False)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "cv_metrics.csv", index=False)

    lr = oof_all[oof_all["model"] == "logreg"]
    era_rows = []
    for lo, hi, label in ERAS:
        g = lr[lr["year"].between(lo, hi)]
        era_rows.append({"era": label, "share_true": g["label"].mean(), **metrics(g["label"], g["score"], g["pred"])})
    era = pd.DataFrame(era_rows)
    era.to_csv(RESULTS_DIR / "cv_by_era.csv", index=False)
    print("\nlogistic regression by era:")
    print(era[["era", "n", "share_true", "auc", "balanced_acc"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
