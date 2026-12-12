# Results summary

Text-only benchmark: how well can a model tell TRUE from FALSE Snopes claims from the claim wording alone?
The Snopes headline is never used (it reveals the verdict). Unkeyed ratings (Mixture, Unproven, ...) are dropped.

- Training pool: **15,135 claims** (1995-2026), 5-fold CV grouped so near-duplicate claims never straddle folds.
- Held-out human-comparison set: **402 screened items** (50% TRUE), never seen in training.
- Main model (logistic regression) on held-out items: **AUC 0.71 [0.66, 0.76]**, **balanced accuracy 0.66 [0.62, 0.71]**, d' = 0.85, c = +0.12.
- Signal-detection convention: signal = TRUE claim; c > 0 means the model leans toward saying FALSE.

## Cross-validation (training pool)

| Model | CV AUC | CV balanced acc. | CV d' |
|---|---|---|---|
| Majority class | 0.5 | 0.5 | 0.23 |
| Naive Bayes | 0.711 | 0.625 | 0.74 |
| Linear SVM | 0.732 | 0.663 | 0.86 |
| Logistic regression | 0.723 | 0.654 | 0.84 |

## Held-out items (the human-comparison set)

| Model | AUC [95% CI] | Balanced acc. [95% CI] | Hit rate | False-alarm rate | d' | c |
|---|---|---|---|---|---|---|
| Majority class | 0.50 [0.50, 0.50] | 0.50 [0.50, 0.50] | 0.0 | 0.0 | 0.0 | 2.81 |
| Naive Bayes | 0.73 [0.68, 0.78] | 0.64 [0.60, 0.69] | 0.52 | 0.23 | 0.78 | 0.33 |
| Linear SVM | 0.71 [0.66, 0.76] | 0.65 [0.61, 0.70] | 0.65 | 0.34 | 0.79 | 0.01 |
| Logistic regression | 0.71 [0.66, 0.76] | 0.66 [0.62, 0.71] | 0.62 | 0.29 | 0.85 | 0.12 |

Per-item predictions for merging with participant data: `results/holdout_predictions.csv` (key: `url`).

## Variants of the logistic-regression model

| Variant | Training claims | CV AUC | Held-out AUC [95% CI] | Held-out balanced acc. |
|---|---|---|---|---|
| baseline | 15135 | 0.723 | 0.71 [0.66, 0.76] | 0.664 |
| +year | 15135 | 0.746 | 0.71 [0.66, 0.76] | 0.659 |
| window_only | 9550 | 0.728 | 0.72 [0.67, 0.76] | 0.669 |
| word_only | 15135 | 0.722 | 0.71 [0.66, 0.76] | 0.667 |

## Cross-validated performance by era (logistic regression)

| era | n | share_true | auc | balanced_acc |
|---|---|---|---|---|
| 1995-2014 | 1364 | 0.263 | 0.641 | 0.59 |
| 2015-2018 | 4221 | 0.17 | 0.696 | 0.623 |
| 2019-2022 | 4681 | 0.403 | 0.702 | 0.64 |
| 2023-2026 | 4869 | 0.334 | 0.742 | 0.674 |

## Figures

### Claims per year and the share rated TRUE

![Claims per year and the share rated TRUE](figures/data_overview.png)

### How Snopes ratings map to TRUE / FALSE

![How Snopes ratings map to TRUE / FALSE](figures/rating_mapping.png)

### ROC: cross-validation folds vs held-out items

![ROC: cross-validation folds vs held-out items](figures/roc_cv_vs_holdout.png)

### Predicted P(TRUE) on held-out items, by real verdict

![Predicted P(TRUE) on held-out items, by real verdict](figures/score_distribution.png)

### Words and phrases the model relies on

![Words and phrases the model relies on](figures/top_ngrams.png)

### Model comparison on held-out items

![Model comparison on held-out items](figures/model_comparison.png)

### Calibration on held-out items

![Calibration on held-out items](figures/calibration.png)

## Caveats

- Claim text is written by Snopes *after* checking, so wording such as "An image authentically shows..." carries some
  editorial framing. Humans see the same wording, so the comparison is fair, but it is not raw social-media text.
- The share of TRUE claims drifts strongly by year; random CV mixes eras, so CV scores are somewhat optimistic
  about predicting genuinely new claims.
- The model is trained with balanced class weights so its threshold suits the 50/50 held-out set.