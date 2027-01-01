# Follow-up experiments

Done **after** the submitted results were final. They change none of the submitted values, models, thresholds or results. They use CORD train receipts and made-up data: parts 1 to 5 mostly part C (600 receipts), part 6 all 800. Validation and test are not used.

**In short:** retraining Qwen halved the wrong answers (238 to 118 of 4,000), and at the 2% target the system accepted 92.2% instead of 70.5% (part 6).

The ideas came from looking at the test results, so the test set cannot be used to judge them. They still need new receipts.

## 1. A threshold that keeps its target (`threshold/`)

The submitted rule aims exactly at the target, with no safety margin. The *careful* rule (Geifman and El-Yaniv, already in `src/decide.py` as `guaranteed`) accepts only as much as it can be 95% sure about.

A threshold was chosen on some receipts and checked on the others, 200 times. Every confidence came from a model that had not trained on that receipt.

| Target | Chosen on | Rule | Accepted | Error | Kept the target |
|---|---|---|---|---|---|
| 5% | 100 receipts | plain, as submitted | 98.0% | 4.8% | 59.5% of tries |
| 5% | 100 receipts | careful | 90.0% | 2.6% | 100.0% |
| 5% | 200 receipts | plain | 98.1% | 4.9% | 56.0% |
| 5% | 200 receipts | careful | 95.4% | 3.3% | 99.0% |
| 5% | 400 receipts | plain | 98.2% | 5.1% | 53.5% |
| 5% | 400 receipts | careful | 96.5% | 3.9% | 87.5% |
| 2% | 100 receipts | plain, as submitted | 86.1% | 1.9% | 59.0% |
| 2% | 100 receipts | careful | 0.0% | none | 100.0% |
| 2% | 200 receipts | plain | 89.0% | 1.9% | 53.5% |
| 2% | 200 receipts | careful | 17.2% | 1.2% | 100.0% |
| 2% | 400 receipts | plain | 91.1% | 2.0% | 52.0% |
| 2% | 400 receipts | careful | 58.0% | 1.2% | 94.5% |

- More receipts alone do not help the plain rule. A safety margin does.
- A margin alone would not have saved the submitted system either. On the easy validation set the careful rule still accepted 99.6%. It needs more receipts, as hard as the new ones, and a margin.
- With 400 receipts to choose on, fewer are left to check on, so those errors vary more.
- From all 600 receipts, the careful rule gives a threshold of **0.3220** for 5% (submitted: 0.0591) and 0.9622 for 2% (submitted: 0.1503).
- The 2% target is still costly. It needs fewer mistakes, not only a better threshold.

**Is its assumption safe?** The careful rule treats answers as independent, but five answers share one receipt. `simulate.py` uses made-up receipts where the true error is known. With mistakes bunched on a few bad receipts, the careful rule kept the 5% target in 93% of 100 tries with 200 receipts, and in 99% with 600. A rule that treats whole receipts as units (Learn then Test with a betting test) kept it in 98% and 99%, but accepted far less with 200 receipts. The simpler rule was kept.

**Limit.** The promise holds only if new receipts are like the ones used to choose the threshold.

## 2. A suggested correction (`second_reader/`)

If the amounts do not add up, and one amount printed on that field's own line makes them add up, ask "Did you mean 68,000?" A person decides.

On part C it made 19 suggestions on 18 receipts, among 190 wrong amounts: 18 right, 1 still wrong, none that would replace a right amount. Receipts 6 and 797 are copies of two test receipts seen before the rule was written. Without them it is 15 of 16.

## 3. A second reader from another model family (`second_reader/`)

The code is here, but there is no result to report.

## 4. What kind of mistakes are left? (`error_types/`)

Each of the 190 wrong answers on part C was sorted by a fixed rule, with the OCR lines as evidence.

| Kind | Answers |
|---|---|
| Wrong line used | 99 |
| Possible label problem | 24 |
| Digit misread | 23 |
| Printed amount missed | 23 |
| Amount invented | 6 |
| Another line of the same field | 5 |
| Other | 10 |

Of the 99 wrong-line answers, 81 have a **blank label**: Qwen gave an amount where nothing should be given. That led to parts 5 and 6. Two new inputs for the confidence score were also tried here (AURC change -0.0013, 95% interval -0.0046 to +0.0006), so they were dropped.

## 5. Learning when to leave a field blank (`blank_step/`)

A small logistic regression may change an amount to blank. It never writes an amount. The rule for keeping it was fixed first: accuracy must rise on part C with the whole 95% interval above zero, and must not fall on part R.

| | Before | After | Change |
|---|---|---|---|
| Part C, 600 receipts, cross-validated | 93.7% | 95.3% | +1.6 points (+1.0 to +2.3), 62 fixed, 14 broken |
| Part R, 200 receipts, used once | 95.2% | 96.6% | +1.4 points (+0.2 to +2.6), 21 fixed, 7 broken |

**Kept.** It did not help the 2% target: 55.4% accepted, against 58.0% before. Part R had been used earlier to choose the prompt.

## 6. Retraining Qwen with LoRA (`retrain/`)

The 800 train receipts were cut into two halves, with look-alikes kept together. One Qwen learned from each half and read the other, so every receipt was read by a model that never saw it. Qwen's own weights stay frozen. `lora.py` adds small trained corrections to its attention layers. It took about 73 minutes of training for each half on a T4, with a peak of 10.3 GB.

Fixed first: the settings (rank 16, 3 passes, step size 1e-4), one run, and the rule. It had to beat part 5, not just the submitted reader: accuracy up with the whole 95% interval above zero, and AURC not worse.

| | Submitted | Blank step | Retrained |
|---|---|---|---|
| Wrong, of 4,000 | 238 | 178 | **118** |
| Accuracy | 94.0% | 95.5% | **97.0%** |
| AURC | 0.0100 | 0.0083 | **0.0038** |
| Wrong: subtotal, tax, total, cash, change | 63, 62, 52, 46, 15 | 51, 37, 45, 32, 13 | 43, 21, 27, 22, 5 |
| 5% target: accepted, error, kept the target | 96.9%, 3.9%, 93% of tries | 98.6%, 3.9%, 93% | 99.9%, 3.0%, 100% |
| 2% target: accepted, error, kept the target | 70.5%, 1.2%, 98% of tries | 61.2%, 1.3%, 98% | 92.2%, 1.2%, 98% |

| Retrained, compared with | Fixed / broken | Accuracy | AURC |
|---|---|---|---|
| Submitted | 145 / 25 | +3.0 points (+2.3 to +3.8) | -0.0062 (-0.0093 to -0.0036) |
| Blank step | 82 / 22 | +1.5 points (+1.0 to +2.1) | -0.0045 (-0.0065 to -0.0027) |

**Kept.** The target rows use the careful rule from part 1, chosen on 400 receipts and checked on the others, 200 times.

**Limits**
- It is one training run. The intervals cover the choice of receipts, not the luck of that run.
- All receipts come from CORD, so the model also learned CORD's labelling habits. New receipts of another kind may gain less.
- Some of its most confident mistakes look like label problems. On receipt 421 the tax label is 104818 and the model said 4,818. Labels were not changed.
- The prompt had been chosen on 200 of these receipts.
- Accepting nothing counts as keeping the target. At 2% that happened in 5% of tries for the submitted reader, 22% for the blank step, and never for the retrained one.

**Run it.** First get the submitted readings of train (notebook 1) into the cache folder. Then:

```bash
python -m pytest -q experiments                                          # 39 tests, no GPU
python experiments/blank_step/try_blank.py blank_step.json               # no GPU
python experiments/retrain/halves.py --out retrain                       # makes the two halves
python experiments/retrain/train_read.py --out retrain                   # 16 GB GPU, about 4 hours on one T4
python experiments/retrain/compare_retrain.py retrain retrain.json       # no GPU
```

## 7. Tried and dropped

- **Enlarging the whole payment block** and asking Qwen again: accuracy fell.
- **Cutting out single lines** and reading each one: on part R no rule for changing an amount was reliable enough (the three rules fixed 3, 7 and 7 answers and broke just as many). As evidence for the confidence it was not clearly better (AURC change 95% interval -0.0040 to +0.0003).

## Papers

- Hu and others, LoRA: [2106.09685](https://arxiv.org/abs/2106.09685)
- Geifman and El-Yaniv, selective classification with a risk bound: [1705.08500](https://arxiv.org/abs/1705.08500)
- Angelopoulos and others, Learn then Test: [2110.01052](https://arxiv.org/abs/2110.01052)
- Waudby-Smith and Ramdas, estimating means by betting: [2010.09686](https://arxiv.org/abs/2010.09686)
- Dunn, Wasserman and Ramdas, two-layer hierarchical models: [1809.07441](https://arxiv.org/abs/1809.07441)

The code was written for this project with help from Claude. None was copied from the papers.
