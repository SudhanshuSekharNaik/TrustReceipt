# Hypotheses and fixed rules

Fixed on: 2026-12-30, in notebook 1 before Git was used (after a first test on part R; before part C, validation or test was read)

## Hypotheses

- **H1, ranking.** The multi-signal score has a lower AURC than token probability on the clean test set.
- **H2, robustness.** From clean to stress, the method's AURC rises less than the baseline's.
- **H3, arithmetic.** Removing arithmetic raises AURC more on receipts where total, cash and change are all present than on
  the rest.

Each is judged on a 95% interval from 1,000 resamples of whole receipts, using the same resamples for both methods.
H1 looks at method minus baseline. H2 looks at the method's rise minus the baseline's rise.
H3 looks at the rise on receipts without all three fields minus the rise on receipts with them.

| Interval of the difference | What we may say |
|---|---|
| Entirely below zero | Evidence for the hypothesis |
| Includes zero | Inconclusive |
| Entirely above zero | Evidence against it |

## Rules fixed in advance

1. **Threshold.** The lowest distinct confidence *above zero* where (1 + wrong accepted) / (1 + accepted) is at or below the
   target. Zero is never a threshold, because it would accept answers that must go to a person.
2. **Nothing qualifies.** Accept nothing. Coverage is 0% and 0 answers are accepted. The official function returns an error of
   0.0 here; the report shows "undefined, nothing accepted" beside it, never as a success.
3. **Scaling.** In cross-validation, means and spreads are computed inside each training fold and applied to its held-out
   fold. The final scaler is fitted on all of part C.
4. **Missing evidence is not agreement.**

| Reading A, this field | Reading B | OCR | Method | Baseline |
|---|---|---|---|---|
| Read | Worked | Worked | Normal score | Normal score |
| Read | Failed | Worked | Reading B signals take their training mean | Normal score |
| Read | Worked | Failed | OCR signals take their training mean | Normal score |
| Read | Failed | Failed | Confidence 0, goes to a person | Normal score |
| Not recoverable | Any | Any | Blank, confidence 0, goes to a person | Same |

   - *Read* means the field was found, even if the JSON around it was broken. Broken JSON is logged. A blank that the model
     really wrote counts as read.
   - *Failed* for Reading B means no usable line, or output cut off at the length limit. *Failed* for OCR means no text.
   - The baseline does not use Reading B or OCR, so their failures do not change it.
   - Training means come from the training fold in cross-validation, and from all of part C in the final model.
   - Confidence 0 is set before thresholds, AURC and coverage are computed, on validation, clean test and stress alike.
   - A sum that cannot be tested gives holds = 0 and fails = 0. An image that cannot be opened gives five blanks with
     confidence 0. Every failure is counted and reported.
5. **Choosing between variants** uses cross-validation on part C only. Test results choose nothing.
6. **2% target.** Results are an observation, not proof. If no test receipt holds an accepted error, the upper limit of 3.0%
   is about *receipts with an error*, not about the error rate among accepted answers.
7. **CSV files.** Values are text with thousands commas ("100,000") and standard quoting. After writing, each file is read
   back and every value must normalise to the same amount as before.
