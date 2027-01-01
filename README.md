# Sentiment analysis under negation and contrast

[![Test pipeline](https://github.com/Dhruv-Anaylst/sentiment-analyzer-bert/actions/workflows/ci.yml/badge.svg)](https://github.com/Dhruv-Anaylst/sentiment-analyzer-bert/actions/workflows/ci.yml)

[**Interactive case**](https://dhruvagnihotri.cv/projects/#sentiment-classification) · [Test a disagreement queue](insights/) · [One-page PDF](PROJECT-BRIEF.pdf)

**Does a small transformer understand “not a disappointment”?** A fine-tuned BERT model and a TF–IDF logistic regression baseline classify the same 72 short product reviews. Every example is synthetic. The data and per-review scores are included so readers can inspect each mistake.

[Data and methodology](docs/STUDY.md) · [Review text](examples/reviews.csv) · [Predictions](reports/predictions.csv) · [Metric table](reports/metrics.csv) · [Tests](tests/)

![Confusion matrices comparing 49 correct predictions for TF–IDF with 55 for BERT](reports/figures/confusion.png)

[Inspect the paired analysis](src/analysis.py)

## Six more correct answers hide a trade-off

BERT gets **55 of 72** right against 49 for TF–IDF. Its macro F1 improves from 0.679 to 0.755. But BERT catches only 12 of 24 positive reviews, down from 17. Eleven positives are classified as negative. A team routing complaints could waste time following up with happy customers.

| Language pattern | TF–IDF correct | BERT correct | TF–IDF log loss ↓ | BERT log loss ↓ |
|---|---:|---:|---:|---:|
| Direct | 22/24 | 22/24 | 0.472 | 0.315 |
| Contrast | 15/24 | 19/24 | 0.866 | 0.604 |
| Negation | 12/24 | 14/24 | 1.069 | 1.238 |

Negation exposes overconfidence. Review **R504**, “The radio is not a disappointment.”, receives a negative score of 0.923. This one mistake survives a 0.90 cutoff. Across 24 matched review families the [paired difference](reports/paired.json) in accuracy is +8.33 percentage points, with a descriptive 95% bootstrap interval of 0 to +16.67 points. This small test cannot establish a general advantage.

![Accuracy by language pattern and correct, incorrect or deferred decisions by confidence](reports/figures/review.png)

A cutoff of 0.80 leaves **29 reviews for people** and 6 errors among the 43 automatically handled. At 0.90, the queue grows to 44 with 1 remaining error. These are illustrative [workload scenarios](reports/coverage.csv). Choosing a threshold requires separate validation, error costs and a realistic class mix.

## Run the experiment

Use Python 3.11 in a fresh virtual environment. Run commands at the repository root.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.report
```

The tests train a small, randomly initialized encoder locally, reload the saved model and check the archived analysis. Rendering uses the five saved report files. Both steps work offline after installation.

```bash
python train.py --report-dir runs/replay
python -m src.report --path runs/replay
python predict.py --text "The radio is not a disappointment." --text "The box is black."
```

The first fit downloads a [pinned Google BERT checkpoint](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/tree/30b0a37ccaaa32f332884b96992754e246e48c5f). For an offline fit, pass `--model-name path/to/checkpoint` with that revision’s config.json, vocab.txt and model.safetensors. The saved classifier and tokenizer stay in the ignored `models/review` directory. Prediction requires a trained bundle and returns JSON scores for all three classes.

Use `--input` to train on a compatible CSV and choose a new `--report-dir` and `--output-dir` for each experiment. Keep private text and generated results outside version control.
