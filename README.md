# TrustReceipt

Reads five amounts from a receipt photo, gives each one a confidence from 0 to 1, and sends the doubtful ones to a person.
Built for the Yavar Labs assignment "Know when you are wrong", on CORD v2.

**Read first:** [report (3 pages, PDF)](report/TrustReceipt_report.pdf), [architecture](docs/architecture.md), [AI-use note](AI_USE.md).

**Demo video:** [1.5 minutes, a real recording of the website](https://youtu.be/K95Whcu5HL8). It shows four CORD test receipts, picked to show right and wrong answers.

**Live demo:** [huggingface.co/spaces/sudhanshu388/TrustReceipt](https://huggingface.co/spaces/sudhanshu388/TrustReceipt). An extra, not part of the measured results.
The four sample receipts open at once. Your own photo needs a free GPU, which Hugging Face limits to a few readings a day for each visitor.
The website starts with a more careful threshold than the submitted one and can suggest a correction. Both were added after the test
and measured on train receipts only ([`follow-up` branch](https://github.com/SudhanshuSekharNaik/TrustReceipt/tree/follow-up/experiments)). The submitted 5% and 2% settings can be chosen there too.

![The demo warning that a made-up receipt does not add up](docs/demo.png)

*The live demo with a made-up receipt. Its printed change is wrong on purpose, and the demo says so.*

**In short:** on clean receipts our score cut AURC by 76.9% against token probability (0.0433 to 0.0100), and by 74.3% on stressed ones
(0.0507 to 0.0130). It accepted 98.8% of clean answers at the 5% target with 5.3% error, so it narrowly missed that target.

## Main result

The test set was opened once, after everything was frozen (code `7939ed8bbca6`). 100 receipts, 500 answers per set.

| | Clean: baseline | Clean: ours | Stress: baseline | Stress: ours |
|---|---|---|---|---|
| AURC, lower is better | 0.0433 | **0.0100** | 0.0507 | **0.0130** |
| Coverage at the 5% target | 100.0% | 98.8% | 99.8% | 98.2% |
| Achieved error at that threshold | 6.4% | 5.3% | 7.4% | 6.1% |
| Coverage at the 2% target | 45.0% | 97.8% | 37.6% | 96.2% |
| Achieved error at that threshold | 4.0% | 4.3% | 4.3% | 4.2% |

Our score ranks answers clearly better than token probability. **Neither method kept its error target**, because validation was
easier than test (2.8% of answers wrong against 6.4%) and our rule had no safety margin, so the thresholds came out too low. The full table with 95% intervals is in
[`report/results_table.md`](report/results_table.md).

## After the test

This is **not part of the result above**. It was done after the test, so it cannot be judged on the test set. Everything here is measured
on the 800 train receipts, and each one was read and scored by models that had not learned from it.

| | Submitted | With a blank step | Qwen retrained (LoRA) |
|---|---|---|---|
| Wrong answers, of 4,000 | 238 | 178 | **118** |
| AURC | 0.0100 | 0.0083 | **0.0038** |
| 5% target: accepted, error | 96.9%, 3.9% | 98.6%, 3.9% | **99.9%, 3.0%** |
| 2% target: accepted, error | 70.5%, 1.2% | 61.2%, 1.3% | **92.2%, 1.2%** |

The two target rows use a stricter threshold rule for all three systems, chosen on 400 receipts and checked on the others, 200 times.
Retraining raised accuracy by 3.0 points over the submitted reader (95% interval 2.3 to 3.8). The rule for keeping it was written first,
and it ran once. It still needs new receipts. The code, and the ideas that did not work, are on the
[`follow-up` branch](https://github.com/SudhanshuSekharNaik/TrustReceipt/tree/follow-up/experiments).

## Install

Python 3.13. Tested on Linux.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q          # 132 tests, no GPU and no download of CORD or the model
```

## Run on new receipts

```bash
python predict.py --images <folder> --out predictions.csv
```

Needs one GPU with 16 GB (peak 9 GB on a T4, about 10 seconds per receipt plus OCR). It also runs on a CPU, much more slowly.
The first run downloads the open model, about 9 GB. No paid service is called.

Try it on the made-up receipts in [`samples/`](samples/README.md):

```bash
python predict.py --images samples --out sample_predictions.csv
```

An image that cannot be opened or read gives five blanks with confidence 0, which go to a person.

## Demo

[`notebooks/demo.ipynb`](notebooks/demo.ipynb) opens a small page where you upload a photo and see the values, the confidences, the
decision and what each check says. Run it on Kaggle or Colab with a T4 GPU. Its public link works only while the notebook runs.

## Rebuild the results table

| Command | What it does | Needs |
|---|---|---|
| `python reproduce.py --quick` | scores the submitted CSV files against the published labels | CPU, minutes |
| `python reproduce.py` | reads the test receipts again, clean and stressed | 16 GB GPU, about 1 hour |
| `python reproduce.py --scratch` | also refits the confidence model and the thresholds | 16 GB GPU, about 4 hours |

Results of the last two go to `reproduced/`. On other hardware or library versions the OCR can read a character
differently, so a few confidences may change noticeably. In a fresh install on a T4, `--quick` gave the submitted table exactly. All 25
values we re-read with `predict.py` were the same, and 2 of 25 confidences moved, one from 0.975 to 0.595. That run used
`notebooks/kaggle_final_check.ipynb`, which is included without its saved output.

These commands rebuild the main table only. The hypothesis tests, the ablation and the look-alike check are in
`notebooks/4_final_test.ipynb`, with their outputs, and their numbers are in `artifacts/phase_10_test.json`.

## How it works

![Architecture](docs/architecture.png)

Blue: existing models, used unchanged. Orange: written for this project. Details: [docs/architecture.md](docs/architecture.md).

1. **Reading A** gives the five values. Every confidence method scores these same values.
2. **Evidence:** the model's token probabilities, a second transcription by the same model (Reading B), an independent OCR, and
   whether the amounts add up.
3. **Confidence:** 19 inputs go into our own logistic regression, fitted on 600 train receipts.
4. **Decision:** accept at or above a threshold chosen on validation. Everything else goes to a person.

The baseline is the probability of the first token of each value.

| Path | What it holds |
|---|---|
| `predict.py`, `reproduce.py` | the two commands above |
| `configs/hypotheses.md` | hypotheses and rules. Fixed in notebook 1, before Git was used, so the Git dates are later |
| `src/official.py` | label, metric and stress code from the brief, unchanged and guarded by a test |
| `src/decoder.py`, `src/readings.py` | our decoding loop, prompts and parsers |
| `src/ocr.py`, `src/signals.py` | OCR lines and the 19 inputs |
| `src/confidence.py`, `src/decide.py` | logistic regression, cross-validation and thresholds |
| `src/bootstrap.py`, `src/metrics.py`, `src/final.py`, `src/table.py` | intervals, metrics, freezing and scoring |
| `artifacts/` | fitted model, thresholds, ablation models, split and the frozen manifest |
| `predictions/` | the four CSV files |
| `notebooks/` | notebooks 1 to 4 are the runs with their outputs. The two Kaggle reading notebooks, the fresh-install check and the demo are included as code only, without saved outputs |
| `samples/` | four made-up receipts with their correct answers |
| `report/` | results table, dataset notes, accepted errors and figures |

`read_part.py` and `try_prompts.py` were used in the first notebook to read train receipts and compare prompts.

## Models

| Model | Used for | Trained on CORD? |
|---|---|---|
| [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct), Apache-2.0, weights unchanged in the submitted system | Readings A and B | The model card does not say |
| PP-OCRv6 small detection and recognition, and the PP-OCR v2 direction classifier, through [RapidOCR](https://github.com/RapidAI/RapidOCR), Apache-2.0 | OCR evidence | The [PP-OCRv6 report](https://arxiv.org/abs/2606.13108) does not name its training sets |

If either model saw CORD in training, accuracy and confidence may look better here than on new receipts.

## Data and credits

- **CORD v2**, NAVER CLOVA, [CC BY 4.0](https://huggingface.co/datasets/naver-clova-ix/cord-v2). Published splits. Labels are scored as published
  and were never edited. Figures and notebooks show CORD images.
- **Selective prediction and its risk bound:** Geifman and El-Yaniv, [arXiv 1705.08500](https://arxiv.org/abs/1705.08500).
- **Calibration error:** Guo and others, [arXiv 1706.04599](https://arxiv.org/abs/1706.04599).
- **Ideas read before designing the score:** ConfBench ([2608.01792](https://arxiv.org/abs/2608.01792)), Beyond Logprobs
  ([2606.24420](https://arxiv.org/abs/2606.24420)), VERDICT ([2610.23933](https://arxiv.org/abs/2610.23933)), FiReIQ
  ([2611.18865](https://arxiv.org/abs/2611.18865)), per-field selective risk control ([2608.14639](https://arxiv.org/abs/2608.14639)),
  and two studies by Ferdous of confidence in small vision-language models on degraded images
  ([2607.22034](https://arxiv.org/abs/2607.22034), [2607.24440](https://arxiv.org/abs/2607.24440)).
  No code was copied from them.
- No employer or client code or data was used.
- AI tools were used. See [`AI_USE.md`](AI_USE.md).
