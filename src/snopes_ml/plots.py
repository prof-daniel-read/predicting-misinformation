"""Matplotlib figures. One palette throughout: TRUE is always blue, FALSE always orange."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve

from .models import MODEL_LABELS

TRUE_C = "#2a78d6"  # blue
FALSE_C = "#eb6834"  # orange
DROP_C = "#b5b3ab"  # neutral grey: unkeyed / dropped
ACCENT = "#6250d6"  # violet: held-out set (not a truth value)
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"

LABEL_COLORS = {1: TRUE_C, 0: FALSE_C}
LABEL_NAMES = {1: "TRUE", 0: "FALSE"}


def set_style():
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK2,
            "axes.edgecolor": AXIS,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlecolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK2,
            "ytick.labelcolor": INK2,
            "legend.frameon": False,
            "lines.linewidth": 2,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def _subtitle(fig, text):
    fig.text(0.0, 1.0, text, color=INK2, fontsize=9.5, ha="left", va="bottom", transform=fig.axes[0].transAxes)


# ---------------------------------------------------------------- data figures


def data_overview(pool: pd.DataFrame, path):
    """Claims per year by verdict (top) and share TRUE among keyed claims (bottom)."""
    df = pool.copy()
    df["cls"] = df["label"].map({1: "TRUE", 0: "FALSE"}).fillna("Unkeyed (dropped)")
    counts = df.pivot_table(index="year", columns="cls", values="url", aggfunc="count", fill_value=0)
    counts = counts.reindex(columns=["FALSE", "TRUE", "Unkeyed (dropped)"], fill_value=0)
    keyed = df.dropna(subset=["label"]).groupby("year")["label"].agg(["mean", "size"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True, gridspec_kw={"height_ratios": [3, 2], "hspace": 0.25})
    bottom = np.zeros(len(counts))
    for col, color in [("FALSE", FALSE_C), ("TRUE", TRUE_C), ("Unkeyed (dropped)", DROP_C)]:
        ax1.bar(counts.index, counts[col], bottom=bottom, color=color, width=0.8, label=col, edgecolor=SURFACE, linewidth=0.6)
        bottom += counts[col].values
    ax1.set_ylabel("Fact-checks")
    ax1.set_title("Snopes fact-checks per year, by verdict")
    ax1.legend(loc="upper left", ncol=3)
    ax1.grid(axis="x", visible=False)

    big = keyed[keyed["size"] >= 50]
    ax2.plot(big.index, big["mean"] * 100, color=TRUE_C, marker="o", markersize=5)
    ax2.axhline(pool["label"].mean() * 100, color=MUTED, linestyle="--", linewidth=1)
    ax2.text(1993.5, pool["label"].mean() * 100 + 2, f"all-years\naverage {pool['label'].mean():.0%}", color=INK2, fontsize=9, ha="left", va="bottom")
    ax2.set_ylabel("% TRUE")
    ax2.set_ylim(0, 60)
    ax2.set_title("Share of keyed claims rated TRUE (years with 50+ claims)", fontsize=11)
    ax2.grid(axis="x", visible=False)
    fig.savefig(path)
    plt.close(fig)


def rating_mapping(pool: pd.DataFrame, path):
    """How each Snopes rating maps onto the binary label."""
    g = pool.groupby("rating_norm").agg(n=("url", "size"), label=("label", "first")).sort_values("n")
    colors = [LABEL_COLORS.get(l, DROP_C) if pd.notna(l) else DROP_C for l in g["label"]]
    fig, ax = plt.subplots(figsize=(8, 7.5))
    ax.barh(g.index, g["n"], color=colors, height=0.7)
    for y, n in enumerate(g["n"]):
        ax.text(n + 60, y, f"{n:,}", va="center", fontsize=8.5, color=INK2)
    ax.set_xscale("linear")
    ax.set_xlabel("Fact-checks")
    ax.set_title("Snopes ratings and how they map to TRUE / FALSE")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, g["n"].max() * 1.12)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (TRUE_C, FALSE_C, DROP_C)]
    ax.legend(handles, ["→ TRUE", "→ FALSE", "dropped (no binary verdict)"], loc="lower right")
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- model figures


def roc_cv_vs_holdout(oof: pd.DataFrame, hold: pd.DataFrame, path):
    """ROC of the logistic-regression model: each CV fold (grey) and the held-out items (violet)."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], color=AXIS, linestyle="--", linewidth=1)
    aucs = []
    for i, (_, g) in enumerate(oof.groupby("fold")):
        fpr, tpr, _ = roc_curve(g["label"], g["score"])
        aucs.append(roc_auc_score(g["label"], g["score"]))
        ax.plot(fpr, tpr, color=MUTED, linewidth=1.2, alpha=0.8, label="CV folds" if i == 0 else None)
    fpr, tpr, _ = roc_curve(hold["label"], hold["p_true"])
    hauc = roc_auc_score(hold["label"], hold["p_true"])
    ax.plot(fpr, tpr, color=ACCENT, linewidth=2.4, label="402 held-out items")
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles, [f"5 CV folds (AUC {min(aucs):.2f}–{max(aucs):.2f})",f"402 held-out items (AUC {hauc:.2f})"], loc="lower right")
    ax.set_xlabel("False-alarm rate (FALSE claims called TRUE)")
    ax.set_ylabel("Hit rate (TRUE claims called TRUE)")
    ax.set_title("ROC: logistic regression on claim text")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.0)
    ax.set_aspect("equal")
    fig.savefig(path)
    plt.close(fig)


def score_distribution(hold: pd.DataFrame, path):
    """Predicted P(TRUE) for held-out items, split by the real verdict."""
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True, sharey=True, gridspec_kw={"hspace": 0.35})
    bins = np.linspace(0, 1, 21)
    for ax, lab in zip(axes, (1, 0)):
        vals = hold.loc[hold["label"] == lab, "p_true"]
        correct = (vals >= 0.5).mean() if lab == 1 else (vals < 0.5).mean()
        ax.hist(vals, bins=bins, color=LABEL_COLORS[lab], edgecolor=SURFACE, linewidth=1.5)
        ax.axvline(0.5, color=INK, linewidth=1.2, linestyle="--")
        ax.set_title(f"Snopes verdict {LABEL_NAMES[lab]} (n={len(vals)}): {correct:.0%} classified correctly", fontsize=10.5)
        ax.set_ylabel("Items")
        ax.grid(axis="x", visible=False)
    axes[0].text(0.51, axes[0].get_ylim()[1] * 0.92, "decision threshold", color=INK2, fontsize=9, va="top")
    axes[1].set_xlabel("Model's predicted probability the claim is TRUE")
    fig.suptitle("Predicted P(TRUE) for the 402 held-out items", x=0.125, ha="left", fontweight="bold", fontsize=12)
    fig.savefig(path)
    plt.close(fig)


def top_ngrams(terms: pd.DataFrame, path):
    """Diverging bars: words/phrases pushing toward TRUE (right) or FALSE (left)."""
    t = terms.sort_values("coef")
    fig, ax = plt.subplots(figsize=(8, 10))
    colors = [TRUE_C if c > 0 else FALSE_C for c in t["coef"]]
    ax.barh(range(len(t)), t["coef"], color=colors, height=0.72)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([f'"{s}"' for s in t["term"]], fontsize=9)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_xlabel("Logistic-regression weight (← evidence for FALSE  |  evidence for TRUE →)")
    ax.set_title("Words and phrases the model relies on most")
    ax.grid(axis="y", visible=False)
    ax.margins(y=0.01)
    fig.savefig(path)
    plt.close(fig)


def model_comparison(holdout_metrics: pd.DataFrame, ablations: pd.DataFrame, path):
    """AUC and balanced accuracy (95% bootstrap CI) on the held-out items."""
    rows = [(MODEL_LABELS[m], r) for m, r in holdout_metrics.set_index("model").iterrows()]
    ablation_names = {"+year": "LR + year", "window_only": "LR, trained 2019-2026 only", "word_only": "LR, word n-grams only"}
    rows += [(ablation_names[v], r) for v, r in ablations.set_index("variant").iterrows() if v in ablation_names]
    labels = [r[0] for r in rows]
    y = np.arange(len(rows))[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, metric, title in [(axes[0], "auc", "AUC"), (axes[1], "balanced_acc", "Balanced accuracy")]:
        est = np.array([r[1][metric] for r in rows])
        lo = np.array([r[1][f"{metric}_lo"] for r in rows])
        hi = np.array([r[1][f"{metric}_hi"] for r in rows])
        is_main = np.array([lab == "Logistic regression" for lab in labels])
        ax.axvline(0.5, color=MUTED, linestyle="--", linewidth=1)
        ax.hlines(y, lo, hi, color=INK2, linewidth=2)
        ax.scatter(est[~is_main], y[~is_main], s=60, color=INK2, zorder=3, edgecolor=SURFACE, linewidth=1.5)
        ax.scatter(est[is_main], y[is_main], s=80, color=ACCENT, zorder=4, edgecolor=SURFACE, linewidth=1.5)
        for yi, e in zip(y, est):
            ax.text(e, yi + 0.28, f"{e:.2f}", ha="center", fontsize=8.5, color=INK2)
        ax.set_title(title, fontsize=11)
        ax.set_xlim(0.45, 0.85)
        ax.grid(axis="y", visible=False)
        ax.text(0.505, y.min() - 0.6, "chance", color=MUTED, fontsize=8.5)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].set_ylim(y.min() - 0.9, y.max() + 0.7)
    fig.suptitle("Model comparison on the 402 held-out items (95% bootstrap CI)", x=0.125, ha="left", fontweight="bold", fontsize=12)
    fig.savefig(path)
    plt.close(fig)


def calibration(hold: pd.DataFrame, path):
    """Reliability curve: when the model says 70% TRUE, are ~70% of those claims TRUE?"""
    frac, mean_pred = calibration_curve(hold["label"], hold["p_true"], n_bins=8, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], color=AXIS, linestyle="--", linewidth=1, label="perfect calibration")
    ax.plot(mean_pred, frac, color=ACCENT, marker="o", markersize=7, label="logistic regression (8 equal-size bins)")
    ax.set_xlabel("Mean predicted P(TRUE)")
    ax.set_ylabel("Observed share TRUE")
    ax.set_title("Calibration on the 402 held-out items")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.legend(loc="upper left")
    fig.savefig(path)
    plt.close(fig)
