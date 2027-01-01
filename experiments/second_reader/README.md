# Second reader and suggested correction

These were done **after** the results in the main README were final. They change nothing there: not the values, the model, the thresholds or any result. Everything is measured on part C of train. Validation and test are not used.

**Why.** On test receipt 040 the model said the total was 48,000. The slip says 68,000. The second reading said 48,000 too, because the same model made both. Both ideas come from looking at that test receipt, so the test set cannot be used to judge them.

1. **Another second reader.** Reading B comes from a model of another family. Three are tried on 40 part R receipts (no result to report). The rule for choosing was written before any of them ran: most right amounts, among those with a usable answer on at least 32 of the 40.
2. **A suggested correction.** If the amounts do not add up, and one amount printed on that field's own line makes them add up, show it as a question: "Did you mean 68,000?" A person decides. Nothing is changed by itself.

| File | Does |
|---|---|
| `second.py` | the rules: choosing a reader, using it, suggesting a correction |
| `read_second.py` | reads receipts with a candidate model (GPU) |
| `compare.py` | measures both on part C (no GPU) |
| `test_second.py` | tests |
