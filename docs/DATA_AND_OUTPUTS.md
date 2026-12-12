# Data and output reference

## Input files (`data/`)

| File | What it is |
|---|---|
| `raw_api/`, `raw_api_v2/` | Raw JSON pages (206 each) downloaded from the **Google Fact Check Tools API**, filtered to publisher Snopes. Each record: claim text, review URL, headline, review date, textual rating. v2 appears to be a second download of the same pages. Not used directly by the code. |
| `pool_all.csv` | **The main input.** 18,510 Snopes fact-checks, 1995–2026, flattened from the API data. Columns below. |
| `pool_all.rds` | The same table in R format. |
| `pool_window.rds` | The 2019–2026 subset (the human-study window), R format. |
| `urls_by_year/urls_YYYY.csv` | The 9,955 keyed claims from 2019–2026, one file per year, with IDs such as `Y2019_0001`. |
| `screening_decisions.csv` | **The 402 hand-screened candidate stimuli** (201 TRUE / 201 FALSE, 2019–2026). Default held-out set. Windows-1252 encoded. |
| `headline_numbers.csv` | Summary counts from the stimulus pipeline. `tests/test_data.py` checks the loaded data against it. |

### `pool_all.csv` columns

| Column | Meaning | Used by the model? |
|---|---|---|
| `claim` | The claim as summarised by Snopes | **Yes**, the only model input |
| `title` | Snopes article headline | **No.** Dropped at load time because it reveals the verdict |
| `rating` / `rating_norm` | Snopes verdict (original / lower-cased) | No (reporting only) |
| `key` | TRUE / FALSE label derived from the rating; NA if no binary verdict | Target label |
| `date` / `review_date` | Date Snopes published the check | Year used only in the `+year` ablation |
| `url` | Snopes article URL | Unique ID; join key |
| `claimant`, `claim_date`, `lang` | Empty / almost empty / nearly all English | No |

### Rating → label mapping

| Label | Snopes ratings | Count |
|---|---|---|
| **TRUE** | True, Correct Attribution, Mostly True, Legit | 4,792 |
| **FALSE** | False, Labeled Satire, Miscaptioned, Mostly False, Fake, Originated as Satire, Incorrect Attribution, Scam | 10,749 |
| dropped | Mixture, Unproven, Legend, Outdated, Unfounded, Research in Progress, Recall, Lost Legend, Misleading, Correct (and "retired" variants) | 2,969 |

### `screening_decisions.csv` columns

| Column | Meaning |
|---|---|
| `url` | Snopes URL (matches `pool_all.csv`) |
| `year`, `truth` | Review year; TRUE/FALSE (always equals `key`) |
| `rank` | Position in a random draw within the year |
| `decision` | `in` (354), `check` (38, needs confirmation), `out` (10) |
| `rule`, `reason` | Screening code and free-text reason. C-codes = label-validity checks (e.g. C1 "partly true, confirm what makes it false"); B-codes = content (graphic/sexual); D-codes = hard to judge standalone |
| `flag` | `sexual` / `offensive` where applicable |

## Output files (`results/`)

| File | Written by | Contents |
|---|---|---|
| `holdout_predictions.csv` | `run_holdout.py` | **One row per study item, main model.** `url`, `year`, `claim`, `rating`, `label` (1 = TRUE), `p_true` (model's probability TRUE), `pred` (model's call, 1 = TRUE). Join to human data on `url`. |
| `holdout_metrics.csv` | `run_holdout.py` | One row per model. For each metric (`auc`, `balanced_acc`, `accuracy`, `hit_rate`, `fa_rate`, `d_prime`, `criterion_c`): estimate plus `_lo` / `_hi` 95% bootstrap CI. |
| `holdout_scores.csv` | `run_holdout.py` | Like `holdout_predictions.csv` but for every model (`model` column; `score` is a probability or, for the SVM, a margin). Git-ignored. |
| `top_ngrams.csv` | `run_holdout.py` | Top 20 TRUE-leaning and 20 FALSE-leaning word n-grams with logistic-regression coefficients. |
| `cv_metrics.csv` | `run_cv.py` | Metrics per model per CV fold. |
| `cv_by_era.csv` | `run_cv.py` | Logistic-regression CV metrics by era, with the share of TRUE claims in each. |
| `cv_oof.csv` | `run_cv.py` | Out-of-fold score for every training claim and model. Git-ignored (large). |
| `ablations.csv` | `run_ablations.py` | One row per variant: training size, CV AUC / balanced accuracy, held-out metrics with CIs. |
| `figures/*.png` | `make_figures.py` | Seven figures (200 dpi); described in the tutorial. |
| `summary.md` | `make_figures.py` | All tables and figures in one page. Regenerated on every run; don't edit by hand. |

Metric definitions are in [`TUTORIAL_interpreting_results.md`](TUTORIAL_interpreting_results.md).
