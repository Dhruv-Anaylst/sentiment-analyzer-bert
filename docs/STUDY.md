# Reproduction notes

## Data design

[Build the corpus](../examples/build_fixture.py) with `python examples/build_fixture.py`. Each row represents one English review. The assigned polarity follows the writer’s overall appraisal. In a contrast the final judgment generally wins. A factual description is neutral. These are authored labels, so ambiguity and the creator’s preferences can affect results.

| Split | Rows | Construction | Permitted use |
|---|---:|---|---|
| Train | 432 | 18 triples expanded over eight products | Fit vocabulary and classifier parameters |
| Validation | 36 | 12 development triples | Choose the BERT checkpoint |
| Test | 72 | Eight triples per pattern, three patterns | Paired evaluation and error analysis |

The header is `id,split,label,slice,family,text`. Use unique IDs, labels negative/neutral/positive, and the split names train/validation/test. Provide all three labels in each split. Fields must be nonempty. [Validation](../src/reviews.py) checks for normalized duplicate text and families shared across partitions. Keep paraphrases, customers and product variants in the same partition when building a new dataset. Text normalization alone cannot detect every paraphrase.

## Fit and selection

- [BERT configuration](../config/training_config.yaml) uses an uncased two-layer encoder, a three-logit classification head, 48 tokens, batches of 24 and seed 42. Train on CPU with AdamW, a linear schedule and gradient clipping at 1.0. A higher token limit is needed to study long reviews.
- The [training history](../reports/history.json) reaches minimum validation loss at epoch 3. By epoch 7, training accuracy reaches 99.3% while validation loss has increased for four consecutive epochs. The test run reloads the lowest-loss checkpoint from disk.
- [Linear comparison](../src/analysis.py) fits word unigrams and bigrams with sublinear TF scaling on the training split alone. Logistic regression uses C = 3 and up to 500 iterations. Both models predict the same test IDs.

The reference run used local files from the revision recorded in the configuration. Library and processor differences can change fine-tuning results. Compare your history and probabilities with the archived CSVs. No model weights or remote inference service are required to audit those tables.

## Metrics and limitations

Macro F1 averages class-level F1 with equal weight. Log loss penalizes probability assigned away from the observed class. Multiclass Brier score is the mean sum of squared differences between the three probabilities and the one-hot label. A confidence cutoff uses the maximum class score, without recalibration. Coverage is the accepted fraction. Accepted accuracy is undefined when none qualify.

Each bootstrap replicate draws 24 entire families with replacement, preserving the two classifiers’ predictions and all three related reviews. The difference counts 12 BERT-only wins and six TF–IDF-only wins. The interval covers the middle 95% of 5,000 resampled differences. It describes the chosen examples and fixed model fits. It does not account for retraining variability, real user language or distribution shift.

A follow-up experiment should set aside real, permissioned reviews grouped by source and time, independently label disputed examples, tune the deferral rule on validation data, and measure the cost of false complaints separately from missed complaints.
