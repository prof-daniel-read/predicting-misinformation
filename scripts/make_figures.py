"""Build all figures and results/summary.md from saved results (no retraining).

Run after run_cv.py, run_holdout.py and run_ablations.py.
"""

import pandas as pd

from snopes_ml import FIGURES_DIR, RESULTS_DIR, plots
from snopes_ml.data import load_pool
from snopes_ml.models import MODEL_LABELS

FIGS = {
    "data_overview": "Claims per year and the share rated TRUE",
    "rating_mapping": "How Snopes ratings map to TRUE / FALSE",
    "roc_cv_vs_holdout": "ROC: cross-validation folds vs held-out items",
    "score_distribution": "Predicted P(TRUE) on held-out items, by real verdict",
    "top_ngrams": "Words and phrases the model relies on",
    "model_comparison": "Model comparison on held-out items",
    "calibration": "Calibration on held-out items",
}


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def fmt_ci(r, m, d=2):
    return f"{r[m]:.{d}f} [{r[m + '_lo']:.{d}f}, {r[m + '_hi']:.{d}f}]"


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plots.set_style()

    pool_all = load_pool(keyed_only=False)
    oof = pd.read_csv(RESULTS_DIR / "cv_oof.csv")
    hold = pd.read_csv(RESULTS_DIR / "holdout_predictions.csv")
    hm = pd.read_csv(RESULTS_DIR / "holdout_metrics.csv")
    ab = pd.read_csv(RESULTS_DIR / "ablations.csv")
    terms = pd.read_csv(RESULTS_DIR / "top_ngrams.csv")
    cvm = pd.read_csv(RESULTS_DIR / "cv_metrics.csv")
    era = pd.read_csv(RESULTS_DIR / "cv_by_era.csv")

    plots.data_overview(pool_all, FIGURES_DIR / "data_overview.png")
    plots.rating_mapping(pool_all, FIGURES_DIR / "rating_mapping.png")
    plots.roc_cv_vs_holdout(oof[oof["model"] == "logreg"], hold, FIGURES_DIR / "roc_cv_vs_holdout.png")
    plots.score_distribution(hold, FIGURES_DIR / "score_distribution.png")
    plots.top_ngrams(terms, FIGURES_DIR / "top_ngrams.png")
    plots.model_comparison(hm, ab, FIGURES_DIR / "model_comparison.png")
    plots.calibration(hold, FIGURES_DIR / "calibration.png")

    # ---- summary.md
    cv_tab = cvm.groupby("model")[["auc", "balanced_acc", "d_prime"]].mean().reindex(list(MODEL_LABELS))
    cv_tab = pd.DataFrame(
        {
            "Model": [MODEL_LABELS[m] for m in cv_tab.index],
            "CV AUC": cv_tab["auc"].round(3),
            "CV balanced acc.": cv_tab["balanced_acc"].round(3),
            "CV d'": cv_tab["d_prime"].round(2),
        }
    )
    ho_tab = pd.DataFrame(
        {
            "Model": [MODEL_LABELS[m] for m in hm["model"]],
            "AUC [95% CI]": [fmt_ci(r, "auc") for _, r in hm.iterrows()],
            "Balanced acc. [95% CI]": [fmt_ci(r, "balanced_acc") for _, r in hm.iterrows()],
            "Hit rate": hm["hit_rate"].round(2),
            "False-alarm rate": hm["fa_rate"].round(2),
            "d'": hm["d_prime"].round(2),
            "c": hm["criterion_c"].round(2),
        }
    )
    ab_tab = pd.DataFrame(
        {
            "Variant": ab["variant"],
            "Training claims": ab["n_train"],
            "CV AUC": ab["cv_auc"].round(3),
            "Held-out AUC [95% CI]": [fmt_ci(r, "auc") for _, r in ab.iterrows()],
            "Held-out balanced acc.": ab["balanced_acc"].round(3),
        }
    )
    era_tab = era[["era", "n", "share_true", "auc", "balanced_acc"]].round(3)

    lr = hm.set_index("model").loc["logreg"]
    n_train = int(ab.loc[ab["variant"] == "baseline", "n_train"].iloc[0])
    parts = [
        "# Results summary",
        "",
        "Text-only benchmark: how well can a model tell TRUE from FALSE Snopes claims from the claim wording alone?",
        "The Snopes headline is never used (it reveals the verdict). Unkeyed ratings (Mixture, Unproven, ...) are dropped.",
        "",
        f"- Training pool: **{n_train:,} claims** (1995-2026), 5-fold CV grouped so near-duplicate claims never straddle folds.",
        f"- Held-out human-comparison set: **{int(lr['n'])} screened items** (50% TRUE), never seen in training.",
        f"- Main model (logistic regression) on held-out items: **AUC {fmt_ci(lr, 'auc')}**, "
        f"**balanced accuracy {fmt_ci(lr, 'balanced_acc')}**, d' = {lr['d_prime']:.2f}, c = {lr['criterion_c']:+.2f}.",
        "- Signal-detection convention: signal = TRUE claim; c > 0 means the model leans toward saying FALSE.",
        "",
        "## Cross-validation (training pool)",
        "",
        md_table(cv_tab),
        "",
        "## Held-out items (the human-comparison set)",
        "",
        md_table(ho_tab),
        "",
        "Per-item predictions for merging with participant data: `results/holdout_predictions.csv` (key: `url`).",
        "",
        "## Variants of the logistic-regression model",
        "",
        md_table(ab_tab),
        "",
        "## Cross-validated performance by era (logistic regression)",
        "",
        md_table(era_tab),
        "",
        "## Figures",
        "",
    ]
    for name, caption in FIGS.items():
        parts += [f"### {caption}", "", f"![{caption}](figures/{name}.png)", ""]
    parts += [
        "## Caveats",
        "",
        "- Claim text is written by Snopes *after* checking, so wording such as \"An image authentically shows...\" carries some",
        "  editorial framing. Humans see the same wording, so the comparison is fair, but it is not raw social-media text.",
        "- The share of TRUE claims drifts strongly by year; random CV mixes eras, so CV scores are somewhat optimistic",
        "  about predicting genuinely new claims.",
        "- The model is trained with balanced class weights so its threshold suits the 50/50 held-out set.",
    ]
    (RESULTS_DIR / "summary.md").write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {len(FIGS)} figures to {FIGURES_DIR} and {RESULTS_DIR / 'summary.md'}")


if __name__ == "__main__":
    main()
