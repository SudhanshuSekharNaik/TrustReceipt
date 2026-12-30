# Architecture

![Receipt photo to accept or person, through two readings, OCR, five groups of inputs and a logistic regression](architecture.png)

Blue: existing models, used as they are. Orange: written for this project.

## 1. Two readings by one model

[Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) reads the photo twice with our own decoding loop
(`src/decoder.py`, `src/readings.py`). The photo is first shrunk to at most 1 megapixel.

- **Reading A** fills in the five fields as JSON. These are the values we submit. Nothing later changes them.
- **Reading B** copies the payment lines as `label | amount | type`. It is only used as evidence.

## 2. An independent OCR

RapidOCR (`src/ocr.py`) finds the words. Our code corrects the tilt, groups words into lines and looks for the name of each field, such as
`TUNAI` or `KEMBALI`.

## 3. Nineteen inputs for each value

| Group | Inputs | What they hold |
|---|---|---|
| Token | 5 | doubt in the first, average and weakest token, the margin to the runner-up, and how close blank came |
| OCR | 5 | support (1 divided by how often the amount is printed), similarity, reading quality, right line, conflict |
| Second reading | 2 | same amount or not, and similarity |
| Arithmetic | 2 | a sum holds, a sum fails |
| Context | 5 | blank or not, and which field (total is the reference) |

The code is in `src/signals.py`. Two rules matter most:

- **Missing evidence is not agreement.** If OCR or Reading B fails, its inputs take their training average.
- **Equal subtotal and total prove nothing.** That is what a copied total looks like, so the bill sum is not tested.

The bill sum may include service, discount or rounding, but only if OCR or Reading B finds them printed under those names.

## 4. One small model for confidence

A logistic regression with an L2 penalty (`src/confidence.py`): 19 weights and a bias, fitted with our own Newton solver on 3,000 answers
from 600 train receipts. We chose a small model because only 190 of those answers were wrong, and because each input can be examined.
Boosted trees were not measurably better.

If a field could not be read, or both OCR and Reading B failed, the confidence is 0 and a person checks it.

## 5. The decision

| Target | Threshold, fixed on validation |
|---|---|
| 5% error (used for `accepted`) | 0.0591 |
| 2% error | 0.1503 |

The rule takes the lowest confidence where (1 + wrong) / (1 + accepted) is within the target (`src/decide.py`). On test the achieved errors
were 5.3% and 4.3%, so neither target was met. The [report](../report/TrustReceipt_report.pdf) explains why.
