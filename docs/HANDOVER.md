# Handover notes

State of the project as of **December 2026**, for whoever picks it up next.

## Status

| Piece | State |
|---|---|
| Data loading, cleaning, train / held-out split | Done, tested |
| Text models (logistic regression, Naive Bayes, linear SVM, baseline) | Done |
| Cross-validation, held-out scoring with bootstrap CIs, d′ / c | Done |
| Ablations (year, 2019–26 only, word-only) | Done |
| Figures + auto-generated `results/summary.md` | Done |
| Comparison with **participant data** | **Not started.** Waiting for human data. The join is ready (`results/holdout_predictions.csv`, key `url`) |
| Stronger models (transformers / LLMs) | Not started; see next steps |

## Decisions made, and why

These were agreed with the project owner. Please don't change them without discussion.

1. **Purpose = benchmark against humans.** The model is scored on exactly the items participants judge.
2. **Never use the Snopes headline (`title`).** It's written after the verdict and leaks it (headlines with
   words like "fake" / "isn't" / "no evidence" are ~94% FALSE). It's dropped in `data.load_pool()`, so it
   can't reach any model; `tests/test_data.py::test_title_never_loaded` enforces this.
3. **Held-out set = the 402 items in `data/screening_decisions.csv`**, all decisions (in / check / out).
   This is deliberately swappable (`--holdout`, `--decisions`) because the final stimulus list isn't fixed.
4. **Drop unkeyed ratings** (Mixture, Unproven, Legend, Outdated, …) to keep a binary task like the human one.
5. **Train on all years (1995–2026).** Restricting to 2019–26 made no material difference (ablation).
6. **Random (stratified, grouped) 5-fold cross-validation**, as requested, rather than a split by date.
   Near-duplicate claims (same first 60 normalised characters) share a fold, and near-copies of study
   items are removed from training.
7. **Python, classic interpretable models only** for now, with balanced class weights and reporting via AUC,
   balanced accuracy, d′ and c.

## Environment notes

- Built on Windows 11, Python 3.12, in a OneDrive-synced folder. Versions used: scikit-learn 1.10.0,
  pandas 3.1.2, numpy 2.5.5, matplotlib 3.11.2. `requirements.txt` sets minimum versions only. If a
  future version changes results, pin to these.
- The machine's **global** scikit-learn was broken (numpy binary mismatch). Always use `.venv`.
- The project is installed into the venv in editable mode (`-e .` in `requirements.txt`), so
  `import snopes_ml` works from scripts and tests.
- The `.venv` folder sits inside OneDrive. If syncing it is slow, exclude it or recreate it elsewhere.

## Known quirks and caveats

- **`data/` is not under version control.** The initial commit contained only the README. Decide
  whether the data may be committed (licence/size; `pool_all.csv` is ~6 MB) or should be shared separately.
- **Provenance:** the data files were produced by someone else's pipeline (Google Fact Check Tools API
  download → R scripts that aren't in this repo). The screening rule codes (B1, C1, D3, …) are explained
  only through the `reason` column. There's no codebook here; ask the pipeline's author for it.
- `screening_decisions.csv` is Windows-1252 encoded, not UTF-8 (handled in `holdout.py`).
- 48 of the 402 held-out items are `check` or `out`, so they may not reach the final study. Rerun with
  `--decisions in` once the stimulus list is final.
- The photo subset (~170 items, "option C" in `headline_numbers.csv`) has **no URL list in the repo**.
- **Snopes house style** leaks a little signal (e.g. "photograph authentically" vs "video authentically").
  Humans see the same text, so the comparison is fair, but mention it in any write-up.
- **The model is overconfident** (see the calibration figure). Use `p_true` as a ranking, not a literal probability.
- The `+year` variant looks better in CV (0.75) than on the study items (0.71). Random CV mixes eras, so year
  "predicts" each year's share of TRUE claims. That's one reason the main model leaves year out.
- Majority-class d′ is ~0.2 in CV rather than 0, an artefact of the log-linear correction with unequal groups.

## Suggested next steps

Roughly in order of value:

1. **Merge with participant data** and run the item-level and paired comparisons described in the
   tutorial (§6 and §14). Compare *which* items humans and the model get wrong.
2. **Freeze the stimulus list**, rerun with it, and commit the resulting `results/`.
3. **Split by date** as a robustness check (train ≤ 2024, test 2025–26). It's closer to predicting genuinely
   new claims. `experiment.py` is the place to add it.
4. **A fine-tuned transformer** (e.g. DeBERTa-v3-base on claim text). It'll likely beat 0.71 AUC, but needs a GPU
   for reasonable speed and is harder to explain.
5. **LLM zero-shot judgements.** Interesting as a "knowledgeable reader" benchmark, but large language models
   may have *memorised Snopes verdicts*. Only claims published after a model's training cutoff are a clean test.
6. If calibrated probabilities are needed, wrap the model in
   `sklearn.calibration.CalibratedClassifierCV` (isotonic or sigmoid) inside the CV loop.

## Where to change things

| Want to… | Edit |
|---|---|
| change how labels are built or what is dropped | `src/snopes_ml/data.py` (`load_pool`) |
| change near-duplicate detection | `src/snopes_ml/data.py` (`dup_key`, `DUP_PREFIX_CHARS`) |
| change features | `src/snopes_ml/features.py` |
| add a model | `src/snopes_ml/models.py` (`make_model`, `MODEL_LABELS`). Scripts loop over `MODEL_LABELS` automatically |
| add a metric | `src/snopes_ml/evaluate.py` (`metrics`) |
| add an ablation | `VARIANTS` in `scripts/run_ablations.py` |
| restyle or add a figure | `src/snopes_ml/plots.py`, then register it in `FIGS` in `scripts/make_figures.py` |

After any change: `pytest`, then rerun the four scripts in order.
