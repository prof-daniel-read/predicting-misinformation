# Tutorial: interpreting the results

This guide is for someone with a few statistics courses (you know about proportions, z-scores,
confidence intervals and regression) but no particular machine-learning background. It goes through
every number in [`results/summary.md`](../results/summary.md) and every figure in
`results/figures/`, using the real results.

All numbers below are for the **main model (logistic regression)** scored on the **402 study items**
unless stated otherwise. If you re-run the pipeline with different settings, the numbers in
`summary.md` will change, but the way to read them stays the same.

---

## 1. The set-up in one picture

```
 Snopes pool (15,541 keyed claims, 1995-2026)
   │
   ├── 402 study items  ──────────────►  HELD-OUT SET  (the model never sees these while learning)
   │   (+ 4 near-copies, discarded)            │
   │                                           ▼
   └── 15,135 remaining claims  ──► TRAIN ──► model ──► P(TRUE) for each of the 402 items
                                     │
                                     └─ also: 5-fold cross-validation inside these 15,135
```

The model answers the same question participants answer: *given this claim, is it TRUE or FALSE?*
The only thing it sees is the **claim text**. It does not see the Snopes headline, photos, the article, or the date.

---

## 2. Why plain "accuracy" is misleading here

In the training pool only **30% of claims are TRUE**. A "model" that always answers FALSE would be
70% accurate there and would have learned nothing. That is the **majority-class** row in the tables, and it's
there as a floor.

The study items are deliberately balanced (201 TRUE / 201 FALSE), so on them always-FALSE gets
exactly 50%. To make numbers comparable across balanced and unbalanced sets we mostly use
**balanced accuracy** and **AUC**, explained below.

> The model is trained with *balanced class weights*: during learning, TRUE claims count about 2.3× as much
> as FALSE ones, so the model acts as if the two were equally common. Without this it would lean
> heavily toward FALSE on the 50/50 study set.

---

## 3. The confusion matrix: where every other number comes from

Each of the 402 items gets a probability `p_true`. If `p_true ≥ 0.5` the model says TRUE, otherwise FALSE.
Cross-tabulating its calls against Snopes' verdict:

|                     | Model says FALSE | Model says TRUE | total |
|---------------------|:---:|:---:|:---:|
| **Snopes: FALSE**   | 142 (correct rejection) | 59 (false alarm) | 201 |
| **Snopes: TRUE**    | 76 (miss) | 125 (hit) | 201 |

From this table:

| Measure | Formula | Value | Plain meaning |
|---|---|---|---|
| **Hit rate** | 125 / 201 | **0.62** | Of the TRUE claims, the share the model accepted |
| **False-alarm rate** | 59 / 201 | **0.29** | Of the FALSE claims, the share the model wrongly accepted |
| **Correct-rejection rate** | 142 / 201 | 0.71 | Of the FALSE claims, the share it rejected |
| **Accuracy** | (125 + 142) / 402 | 0.66 | Overall share correct |
| **Balanced accuracy** | (0.62 + 0.71) / 2 | **0.66** | Average of "right on TRUE items" and "right on FALSE items" |

On a 50/50 set accuracy and balanced accuracy coincide. On the unbalanced training data (cross-validation) they
differ, and balanced accuracy is the one to quote.

"Signal" here is a **TRUE** claim, so a *hit* means accepting a true claim and a *false alarm* means
accepting a false one. Use the same convention for the human data.

---

## 4. Signal-detection measures: d′ and c

These separate **ability to discriminate** from **tendency to say one answer more than the other**, the same
way they're usually computed for participants.

- **d′ (d-prime)** = z(hit rate) − z(false-alarm rate)
  0 = can't tell TRUE from FALSE; larger = better discrimination. Roughly: 0.5 is weak, 1 is moderate, 2 is strong.
- **c (criterion)** = −[z(hit rate) + z(false-alarm rate)] / 2
  0 = no bias; **positive c = leans toward saying FALSE** (sceptical); negative c = leans toward TRUE (credulous).

Worked through for our model:

```
corrected hit rate  = (125 + 0.5) / (201 + 1) = 0.621   →  z = +0.309
corrected FA rate   = ( 59 + 0.5) / (201 + 1) = 0.295   →  z = −0.540
d′ = 0.309 − (−0.540) = 0.85
c  = −(0.309 + (−0.540)) / 2 = +0.12   (slightly sceptical)
```

The "+0.5 / +1" is the **log-linear correction** (Hautus, 1995). It stops d′ becoming infinite when
someone has a 100% or 0% rate. **Apply the same correction to participants** or the comparison
isn't like for like. The code is `snopes_ml.evaluate.sdt()`.

> Quirk: the majority-class baseline shows d′ ≈ 0.2 in cross-validation rather than exactly 0. That's
> an artefact of the correction when the TRUE and FALSE groups differ in size. Ignore it.

---

## 5. AUC and the ROC curve

The decision rule "TRUE if p ≥ 0.5" is one choice. Move the cut-off and hits and false alarms
change together. The **ROC curve** (`figures/roc_cv_vs_holdout.png`) plots hit rate against false-alarm
rate for *every* possible cut-off.

![ROC](../results/figures/roc_cv_vs_holdout.png)

- The diagonal dashed line is guessing.
- A curve bowing toward the top-left corner means better discrimination.
- **AUC** (area under the curve) has a very intuitive meaning: *pick one TRUE and one FALSE claim at
  random; AUC is the probability the model gives the TRUE one the higher score.*
  Our **AUC = 0.71**: right 71% of the time on such pairs. 0.5 = chance, 1.0 = perfect.
- AUC doesn't depend on the cut-off or on the share of TRUE items, which is why we rely on it most.

The grey lines are the five cross-validation folds (section 7). The violet line is the 402 study
items. They nearly overlap, which suggests the study items are about as hard for the model as Snopes claims in general.

If you've met AUC in a stats course as the **Mann-Whitney U / concordance (C) statistic**, it's the same thing.

---

## 6. Confidence intervals

Numbers like **AUC 0.71 [0.66, 0.76]** carry a 95% confidence interval from the **bootstrap**:
we resampled the 402 items with replacement 2,000 times (keeping 201 TRUE / 201 FALSE each time),
recomputed the metric each time, and took the 2.5th and 97.5th percentiles.

The interval only reflects *which items happened to be in the test set*. It doesn't reflect
randomness in training, which is small here (the cross-validation folds agree to within ±0.01 AUC).

**Comparing to humans.** Don't just check whether two CIs overlap; that test is very conservative.
Because the model and the participants judge the *same items*, use a **paired** comparison:
- item level: correlate the model's `p_true` with the proportion of participants who said TRUE;
- accuracy: a paired bootstrap over items of (human accuracy − model accuracy), or a mixed model
  with random effects for participant and item, with "model" added as an extra pseudo-participant.

---

## 7. Cross-validation vs held-out results

There are two kinds of evaluation in `summary.md`:

1. **Cross-validation (CV)** on the 15,135 training claims. These are split into 5 parts. The model is trained on 4
   and tested on the 5th, rotating 5 times, so every claim is predicted once by a model that hasn't seen it.
   Near-duplicate claims are kept in the same part so the model can't "recognise" a repeat. CV uses a lot of
   data, so it gives stable estimates.
2. **Held-out** on the 402 study items: the model is trained on all 15,135 claims and then scored once on
   the study items. These are the numbers to compare with humans.

| | AUC | Balanced accuracy |
|---|---|---|
| Cross-validation (15,135 claims) | 0.72 | 0.65 |
| Held-out study items (402) | 0.71 | 0.66 |

When the two agree like this, the model isn't overfitted to its training data, and the study items are typical.
If held-out were much *worse* than CV, the study items would be unusually hard for a text model (or
different in kind). If held-out were much *better*, it would be worth checking for leakage.

**Model comparison** (`figures/model_comparison.png`): Naive Bayes, linear SVM and logistic regression all land
at AUC 0.71–0.73 with heavily overlapping intervals. None is meaningfully better. Logistic regression is
the main model because its weights are the easiest to interpret.

![Model comparison](../results/figures/model_comparison.png)

---

## 8. The score distribution: how confident is the model?

![Score distribution](../results/figures/score_distribution.png)

Each panel is a histogram of `p_true` for one group of items. A perfect model would put all blue
(TRUE) items at the far right and all orange (FALSE) items at the far left. In ours:

- FALSE items pile up near 0 (the model is often sure a claim is false), with a long tail to the right
  (71% correctly below 0.5).
- TRUE items are spread out much more (62% above 0.5). The model finds "this sounds false" easier to
  spot than "this sounds true".

---

## 9. Calibration: can you take `p_true` literally?

![Calibration](../results/figures/calibration.png)

Items are grouped into 8 bins by predicted probability. For each bin, the plot shows the average prediction (x)
against the share that was actually TRUE (y). On the diagonal = "when it says 70%, it's right 70% of
the time".

Our curve is **flatter than the diagonal**: when the model says ~5% it's really ~18%, and when it says
~90% it's really ~70%. The model is **overconfident**. That's common for this kind of model and doesn't
affect AUC, accuracy or d′. But **treat `p_true` as a ranking score, not a literal probability**. If
you need real probabilities, see "next steps" in `HANDOVER.md`.

---

## 10. What has the model learned? (top n-grams)

![Top n-grams](../results/figures/top_ngrams.png)

The bars show the 20 words/phrases with the largest positive weights (push toward TRUE, blue) and
the 20 with the largest negative weights (push toward FALSE, orange).

How to read the weights:
- They're logistic-regression coefficients, so they act on the **log-odds** of TRUE, as in any logistic
  regression. But each feature is a TF-IDF value (a scaled frequency, usually between 0 and ~0.3), not a 0/1
  dummy, so **compare their size and direction; don't turn them into odds ratios.**
- With tens of thousands of overlapping features, the weights share credit in odd ways. For example,
  "2021" pushes toward TRUE but "in 2021" pushes toward FALSE. Look at the overall picture rather than single words.
- They're **associations in Snopes' choices of what to check**, not causal facts about truth.

What the current list suggests:
- **Snopes' own wording carries signal.** "photograph authentically" / "authentically depicts" → TRUE;
  "video authentically", "an image", "a photograph" → FALSE. Snopes writes the claim summaries,
  so part of what the model detects is house style. Participants see the same wording, so the
  human comparison is fair, but describe this as a limitation.
- **Reported speech** ("said", "biden said") leans TRUE: many checked quotes are real.
- **Sensational topics** ("dead", "arrested for", "missing", "plane", "on facebook", "votes") lean FALSE.
- **Era**: "2016" leans FALSE, "2021" leans TRUE, which matches the swings over the years in figure 11.

No "verdict" words (fake, hoax, debunked) appear, which is a reassuring leakage check.

---

## 11. The data figures

![Data overview](../results/figures/data_overview.png)

Top: fact-checks per year, coloured by verdict (grey = Mixture/Unproven etc., dropped). Bottom: the share
of TRUE among keyed claims. It swings from ~12% (2015–16) to 51% (2021). This matters because:
- a model trained on one era carries that era's base rate;
- the **"by era"** table shows CV is weakest on old claims (AUC 0.64 for 1995–2014) and best on recent ones
  (0.74 for 2023–26). The study items are all 2019–2026, which works in the model's favour.

`figures/rating_mapping.png` shows how each Snopes rating was turned into TRUE / FALSE / dropped.
Note that "Mostly True" counts as TRUE and "Mostly False" and "Miscaptioned" count as FALSE. These borderline
categories are where both models and humans can reasonably disagree with the label.

---

## 12. The ablation ("variants") table

Each row changes one thing about the main model:

| Variant | What changed | Held-out AUC | Takeaway |
|---|---|---|---|
| baseline | (the main model) | 0.71 | reference |
| +year | the year is also a feature | 0.71 | Helps CV (0.75) but not the study items: CV mixes eras, so year "predicts" base rates there |
| window_only | trained on 2019–26 claims only | 0.72 | Old claims neither help nor hurt much |
| word_only | no character n-grams | 0.71 | Simpler features do as well |

The overall message: **~0.71 AUC is about the ceiling for "bag of words" on this task.** Better scores
would need models that understand meaning (see `HANDOVER.md`).

---

## 13. Worked examples from `holdout_predictions.csv`

| Claim (abridged) | Snopes | `p_true` | Verdict |
|---|---|---|---|
| Chipotle filed for bankruptcy and will close all of its locations… | False | 0.004 | confident, correct |
| Kevin McCarthy said Trump "bears responsibility" for Jan. 6 | Correct Attribution | 0.986 | confident, correct |
| Triscuit crackers are so named because they are "baked by electricity" | True | 0.021 | **confident, wrong.** It sounds like a made-up "fun fact" |
| James Talarico received treatment at a mental health facility in Ohio (2026) | False | 0.972 | **confident, wrong.** Specific dates and names make it sound like news |
| Authentic photos show wild cannabis growing in the Himalayas | True | 0.498 | undecided |

Patterns you'll notice: the model is fooled by claims that **sound** like typical true or false items.
This is also a reasonable hypothesis about where *humans* go wrong. Comparing the model's and
the participants' errors item by item could be one of the more interesting analyses.

Accuracy differs by Snopes rating (from the 402 items): Labeled Satire 85%, Fake 79%, plain True 62%,
Mostly True 50%, Incorrect Attribution 44%. Several of these groups have fewer than 30 items, so treat them as hints.

---

## 14. Joining the model's predictions to participant data

`results/holdout_predictions.csv` columns: `url`, `year`, `claim`, `rating`, `label` (1 = TRUE),
`p_true`, `pred` (model's call, 1 = TRUE).

**R**
```r
library(dplyr)
model  <- read.csv("results/holdout_predictions.csv")
humans <- read.csv("path/to/responses.csv")        # one row per participant x item, with a url column
                                                   # and said_true (1 = participant said TRUE)
item_level <- humans |>
  group_by(url) |>
  summarise(prop_said_true = mean(said_true), n = n()) |>
  inner_join(model, by = "url")

cor.test(item_level$p_true, item_level$prop_said_true, method = "spearman")  # do they find the same items "true-sounding"?
with(item_level, table(model_correct = pred == label,
                       humans_correct = (prop_said_true > .5) == label))     # who gets which items right
```

**Python**
```python
import pandas as pd
model  = pd.read_csv("results/holdout_predictions.csv")
humans = pd.read_csv("path/to/responses.csv")
items  = humans.groupby("url")["said_true"].mean().rename("prop_said_true").reset_index().merge(model, on="url")
print(items[["p_true", "prop_said_true"]].corr(method="spearman"))
```

For participant-level d′ and c with the same correction as the model:
```python
from snopes_ml.evaluate import sdt
sdt(y_true=participant_df["label"], y_pred=participant_df["said_true"])   # -> hit_rate, fa_rate, d_prime, criterion_c
```

---

## 15. Quick FAQ

**Is 66% good?** It's well above chance from wording alone, with no world knowledge. Whether it's "good"
depends on the human numbers. That's the point of the benchmark.

**Why not use the Snopes headline? It would score much higher.** Because it's written after the verdict
("…isn't what it seems"). A model using it would be reading the answer, not judging the claim.

**Could the model have memorised the study items?** No. They and any near-copies are removed before
training, and `pytest` checks this every time.

**Which number should I report?** Held-out AUC and balanced accuracy with CIs, plus d′ and c for the
comparison with participants. Report CV as a robustness check.
