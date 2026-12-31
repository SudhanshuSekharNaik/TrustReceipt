# AI-use note

**Tools.** ChatGPT (OpenAI) and Claude (Anthropic).

**ChatGPT.** Finding and analysing about 10 papers on document extraction, confidence and selective prediction, and reviewing the design for data leakage, statistics and hardware limits.

**Claude.** Proposing the design, writing most of the code, tests and notebooks, debugging, and drafting the README and report. It also suggested causes for the 20 accepted errors.

**Website.** Claude also built the demo website, using ideas from the open claude-skills repository. I deployed and tested it.

**My part.** I set the direction, including the decision to build the decoder, signals and confidence model from scratch. I reviewed the design and passed on corrections, ran the experiments on Colab and Kaggle, compared the two platforms, tested the demo, and checked the accepted errors against the receipt photos.

**A mistake I caught.** One of Claude's tests (`test_prompts_and_choice`) failed on my Colab run. It assumed that no prompt had been chosen yet, but my saved results already had one. I reported it, and we traced it to the test, not the results. It was fixed before the test set was opened.

**Commit history.** The work began in notebooks and moved to Git later, so the first commit is one large import. The notebooks are included with their outputs.