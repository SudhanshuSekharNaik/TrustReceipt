# Follow-up experiments

Done **after** the submitted results were final. They change none of the submitted values, models, thresholds or results. They use CORD train part C (600 receipts) and made-up data. Validation and test are not used.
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
- With 400 receipts to choose on, fewer are left to check on, so those errors vary more.
- From all 600 receipts, the careful rule gives a threshold of **0.3220** for 5% (submitted: 0.0591) and 0.9622 for 2% (submitted: 0.1503).
- The 2% target is still costly. It needs fewer mistakes, not only a better threshold.

**Is its assumption safe?** The careful rule treats answers as independent, but five answers share one receipt. `simulate.py` uses made-up receipts where the true error is known. With mistakes bunched on a few bad receipts, the careful rule kept the 5% target in 93% of 100 tries with 200 receipts, and in 99% with 600. A rule that treats whole receipts as units (Learn then Test with a betting test) kept it in 98% and 99%, but accepted far less with 200 receipts. The simpler rule was kept.

**Limit.** The promise holds only if new receipts are like the ones used to choose the threshold.

## 2. A suggested correction (`second_reader/`)

If the amounts do not add up, and one amount printed on that field's own line makes them add up, ask "Did you mean 68,000?" A person decides.

On part C it made 19 suggestions on 18 receipts, among 190 wrong amounts: 18 right, 1 still wrong, none that would replace a right amount. Receipts 6 and 797 are copies of two test receipts seen before the rule was written. Without them it is 15 of 16.

## 3. A second reader from another model family (`second_reader/`)

The code is ready but **has not been run yet**, so there is no result.

## Papers

- Geifman and El-Yaniv, selective classification with a risk bound: [1705.08500](https://arxiv.org/abs/1705.08500)
- Angelopoulos and others, Learn then Test: [2110.01052](https://arxiv.org/abs/2110.01052)
- Waudby-Smith and Ramdas, estimating means by betting: [2010.09686](https://arxiv.org/abs/2010.09686)
- Dunn, Wasserman and Ramdas, two-layer hierarchical models: [1809.07441](https://arxiv.org/abs/1809.07441)

The code was written for this project with help from Claude. None was copied from the papers.
