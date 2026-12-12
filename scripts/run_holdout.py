"""Fit every model on the full training pool and score the held-out (human) items.

Outputs:
  results/holdout_predictions.csv  one row per held-out item, logistic regression
                                   (url, claim, label, p_true, pred) - merge with human data on url
  results/holdout_scores.csv       the same for every model (long format)
  results/holdout_metrics.csv      metrics with bootstrap 95% CIs, per model
  results/top_ngrams.csv           words/phrases that push the LR model to TRUE / FALSE
"""

import argparse

import pandas as pd

from snopes_ml import RESULTS_DIR
from snopes_ml.evaluate import bootstrap_ci, ci_row
from snopes_ml.experiment import fit_and_score, load_split
from snopes_ml.holdout import DEFAULT_HOLDOUT
from snopes_ml.interpret import top_terms
from snopes_ml.models import MODEL_LABELS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--holdout", default=DEFAULT_HOLDOUT, help="CSV with a url column of items humans judge")
    ap.add_argument("--decisions", nargs="*", help="keep only these screening decisions, e.g. in")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    train, holdout = load_split(args.holdout, args.decisions)
    print(f"train {len(train)} | held-out {len(holdout)} ({holdout['label'].mean():.0%} true)")

    all_preds, metric_rows = [], []
    for name in MODEL_LABELS:
        model, preds = fit_and_score(train, holdout, name)
        all_preds.append(preds.assign(model=name))
        ci = bootstrap_ci(preds["label"], preds["score"], preds["pred"])
        metric_rows.append(ci_row({"model": name, "n": len(preds)}, ci))
        e = ci["estimate"]
        print(
            f"  {MODEL_LABELS[name]:<22} AUC {e['auc']:.3f} [{ci.loc['auc', 'ci_low']:.3f}, {ci.loc['auc', 'ci_high']:.3f}]"
            f"  bal.acc {e['balanced_acc']:.3f}  d' {e['d_prime']:.2f}  c {e['criterion_c']:+.2f}"
        )
        if name == "logreg":
            out = preds.rename(columns={"score": "p_true"})
            out.to_csv(RESULTS_DIR / "holdout_predictions.csv", index=False)
            top_terms(model, n=20).to_csv(RESULTS_DIR / "top_ngrams.csv", index=False)

    pd.concat(all_preds, ignore_index=True).to_csv(RESULTS_DIR / "holdout_scores.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(RESULTS_DIR / "holdout_metrics.csv", index=False)


if __name__ == "__main__":
    main()
