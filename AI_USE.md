# AI-use note

**Tools.** ChatGPT (OpenAI) and Claude (Anthropic).

**ChatGPT.** Finding and analysing nine papers on document extraction, confidence and selective prediction, and reviewing the design for data leakage, statistics and hardware limits.

**Claude.** Proposing the design, writing most of the code, tests and notebooks, debugging, drafting the README and report, and checking the finished repository. It also suggested causes for the 20 accepted errors.

**Website.** Claude also built the demo website, using ideas from the open claude-skills, Hallmark and unslop repositories. I deployed and tested it.

**After the test.** Claude also proposed and wrote the follow-up experiments on the `follow-up` branch, including the hand-written LoRA, and a second Claude agent reviewed that code. I chose to do them and ran them on Colab and Kaggle.

**My part.** I set the direction, including the decision to build the decoder, signals and confidence model from scratch. I reviewed the design and passed on corrections, ran the experiments on Colab and Kaggle, compared the two platforms, tested the demo, and checked the accepted errors against the receipt photos.

**A mistake I caught.** One of Claude's tests (`test_prompts_and_choice`) failed on my Colab run. It assumed that no prompt had been chosen yet, but my saved results already had one. I reported it, and we traced it to the test, not the results. It was fixed before the test set was opened.

**Commit history.** The work moved from notebooks to Git later, so the first commit is one large import. The notebooks still contain Claude's messages to me, including practice interview questions.
