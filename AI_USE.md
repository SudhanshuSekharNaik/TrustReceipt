# AI-use note

**Tools.** ChatGPT (OpenAI) and Claude (Anthropic).

**ChatGPT.** Found and analysed nine papers, and reviewed the design for data leakage, statistics and hardware limits.

**Claude.** Proposed the design, wrote most of the code, tests and notebooks, debugged, drafted the README and report, and suggested causes for the 20 accepted errors. After the test it also wrote the follow-up experiments, including the hand-written LoRA. It built the demo website, using ideas from the open claude-skills, Hallmark and unslop repositories, and edited and captioned the demo video from my screen recording.

**My part.** I set the direction, including building the decoder, signals and confidence model from scratch. I reviewed the design and passed on corrections, ran the experiments on Colab and Kaggle, deployed and tested the website, and checked the accepted errors against the receipt photos.

**A mistake I caught.** One of Claude's tests failed on my Colab run because it assumed that no prompt had been chosen yet. I reported it, and we traced it to the test, not the results. It was fixed before the test set was opened.

**Commit history.** The work moved from notebooks to Git later, so the first commit is one large import. The notebooks still contain Claude's messages to me, including practice interview questions.
