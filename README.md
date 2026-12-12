# predicting-misinformation

**Can a computer tell true claims from false ones using only the wording?**

This project trains a simple, transparent machine-learning model on ~15,000 Snopes fact-checks and
scores it on the **402 claims that participants judge in our human study**. It gives a machine
benchmark to compare human accuracy against, using the same measures (accuracy, d′, response bias c).

**Headline result:** reading only the claim text, the model scores **AUC 0.71** and
**66% balanced accuracy** (d′ = 0.85) on the 402 study items, where guessing gives 50%.
Full tables and figures: [`results/summary.md`](results/summary.md).

---

## Documentation

| Read this | If you want to |
|---|---|
| [`docs/TUTORIAL_interpreting_results.md`](docs/TUTORIAL_interpreting_results.md) | **Understand what the numbers and figures mean** (start here if you are new to ML metrics) |
| [`docs/HANDOVER.md`](docs/HANDOVER.md) | Know what's been decided and why, what's unfinished, known quirks, and suggested next steps |
| [`docs/DATA_AND_OUTPUTS.md`](docs/DATA_AND_OUTPUTS.md) | Look up what each input file / output column contains |
| [`results/summary.md`](results/summary.md) | See the latest results (auto-generated) |

---

## Quick start

Requires Python 3.10+ (developed on 3.12, Windows). Always use the project's own virtual
environment. The machine's global scikit-learn install was broken when this was built.

```bash
# 1. one-off setup (from the repository root)
py -3.12 -m venv .venv                                   # macOS/Linux: python3 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt  # macOS/Linux: .venv/bin/python ...

# 2. check the data and the no-leakage guarantees
.venv/Scripts/python -m pytest

# 3. run the analysis (about 4 minutes in total on a laptop)
.venv/Scripts/python scripts/run_cv.py           # cross-validation on the training pool
.venv/Scripts/python scripts/run_holdout.py      # train on everything, score the 402 study items
.venv/Scripts/python scripts/run_ablations.py    # model variants (with year, 2019-26 only, ...)
.venv/Scripts/python scripts/make_figures.py     # figures + results/summary.md
```

Run the scripts in that order: `make_figures.py` reads the CSVs the other three write.
Results are deterministic (random seed 42).

### Scoring a different set of items

Every script accepts `--holdout <csv>` (any CSV with a `url` column of Snopes URLs) and
`--decisions in check ...` (keep only those screening decisions). Pass **the same flags to all three
run scripts** so that training always excludes the items being scored. Example: only items that passed screening outright:

```bash
.venv/Scripts/python scripts/run_cv.py       --decisions in
.venv/Scripts/python scripts/run_holdout.py  --decisions in
.venv/Scripts/python scripts/run_ablations.py --decisions in
.venv/Scripts/python scripts/make_figures.py
```

---

## How it works (one paragraph)

Each claim's text is converted into counts of words, word pairs and short character sequences
(TF-IDF). A logistic regression learns which of these patterns are more common in TRUE versus FALSE
claims. It's trained on every keyed Snopes claim from 1995 to 2026 **except** the 402 study items and
any near-copies of them. The trained model then gives each study item a probability of being TRUE.
The **Snopes headline is never used**: it is written after the verdict ("…is fake") and would give
the answer away. Claims rated Mixture, Unproven, Legend, etc. are dropped because they have no
TRUE/FALSE answer.

## Repository layout

```
data/                     input data (see docs/DATA_AND_OUTPUTS.md)
src/snopes_ml/
  data.py                 load + clean pool_all.csv, drop the headline, near-duplicate groups, train/held-out split
  holdout.py              read the list of held-out (study) items from any CSV with a url column
  features.py             TF-IDF features from the claim text
  models.py               logistic regression (main), Naive Bayes, linear SVM, majority-class baseline
  experiment.py           cross-validation loop; fit-and-score on the held-out items
  evaluate.py             AUC, balanced accuracy, hit/false-alarm rates, d', c, bootstrap CIs
  interpret.py            which words push the model toward TRUE / FALSE
  plots.py                matplotlib figures (TRUE always blue, FALSE always orange)
scripts/                  the four entry points listed above
tests/test_data.py        integrity + leakage tests (e.g. no study item or headline in training)
results/                  outputs: CSVs, figures/, summary.md
docs/                     tutorial, handover notes, data dictionary
```

## Most useful output

`results/holdout_predictions.csv` has one row per study item: the model's probability that the claim is
TRUE (`p_true`) and its yes/no call (`pred`). **Join it to participant data on `url`** to compare
the model and the humans item by item. The tutorial has R and Python code for this.
