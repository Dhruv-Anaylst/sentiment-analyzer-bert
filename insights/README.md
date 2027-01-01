# Which errors would a review queue catch?

[Project overview](../README.md) · [Paired predictions](../reports/predictions.csv) · [Reviews](../examples/reviews.csv) · [Evaluation design](../docs/STUDY.md)

**Reviewing only disagreements would put 8 of 17 BERT mistakes in front of a reviewer.** That queue holds 20 of 72 examples. The other nine errors look deceptively safe because the models agree.

![Of 17 BERT prediction errors, eight occur on disputed reviews and nine on agreements.](result.svg)

BERT makes an error on 40% of disputed cases and 17.3% of agreed cases. Of the 20 disagreements, BERT alone gets 12 right, TF–IDF alone gets six right and both miss two. Automatically switching every disputed prediction to TF–IDF would lose six correct labels.

**Decision.** Use disagreement to prioritize manual checks and reserve a random sample of agreements to measure shared errors. These are synthetic examples. Estimate review time and error costs on a separate sample before choosing a routing policy.

## Reproduce the comparison

Run from the repository root with Python 3.11 or newer. The [calculation](review.py) reads the committed data directly and uses only the standard library.

```sh
python -m insights.review
python -m unittest insights.test_review
python -m insights.review --check
```

The [tests](test_review.py) cover the calculation and invalid inputs. The final command checks the saved figure. After reviewing a change to the data or method, run `python -m insights.review --write` to refresh it.
