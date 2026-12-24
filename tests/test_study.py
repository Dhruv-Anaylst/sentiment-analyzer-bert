import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from src.analysis import metrics, paired_interval
from src.evaluate import full_evaluation
from src.reviews import load_reviews, CLASSES
from examples.build_fixture import records

DATA = Path("examples/reviews.csv")


def test_fixture_and_splits():
    parts = load_reviews(DATA)
    assert [len(v) for v in parts.values()] == [432, 36, 72]
    with DATA.open(encoding="utf8") as f:
        assert list(csv.reader(f))[1:] == [list(row) for row in records()]
    assert len(set(r["family"] for r in parts["test"])) == 24


@pytest.mark.parametrize(
    "field,value,match",
    [
        (0, "R001", "identifier"),
        (0, "=BAD", "identifier"),
        (1, "future", "partition"),
        (2, "strong", "class"),
        (3, "*", "slice"),
        (4, "template-1", "Family"),
        (5, "  THE   SPEAKER is TERRIBLE. ", "Repeated"),
        (5, "   ", "Incomplete"),
    ],
)
def test_reject_corrupt_data(tmp_path, field, value, match):
    rows = [list(r) for r in records()]
    rows[-1][field] = value
    with (tmp_path / "bad.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "split", "label", "slice", "family", "text"])
        writer.writerows(rows)
    with pytest.raises(ValueError, match=match):
        load_reviews(tmp_path / "bad.csv")


@pytest.mark.parametrize(
    "scores", [[0, 0, 0], [-1, 1, 1], [np.nan, 0, 1], [0.5, 0.5], [0.1, 0.1, 0.1]]
)
def test_invalid_probabilities(scores):
    with pytest.raises(ValueError):
        metrics([0], [scores])


def test_missing_label_keeps_confusion_axes():
    result = full_evaluation([0, 1, 1], [0, 0, 1])
    assert result["confusion_matrix"].tolist() == [[1, 0, 0], [1, 1, 0], [0, 0, 0]]
    assert result["metrics"]["accuracy"] == pytest.approx(2 / 3)


def test_family_resampling_is_paired():
    y = np.array([0, 1, 2] * 2)
    p = np.eye(3)[y]
    r = paired_interval(y, p, p, ["a"] * 3 + ["b"] * 3)
    assert r["low"] == r["high"] == r["delta"] == 0
    assert r["groups"] == 2


def test_archived_scores_reconcile():
    observed = pd.read_csv("reports/predictions.csv")
    rows = load_reviews(DATA)["test"]
    assert observed.id.tolist() == [r["id"] for r in rows]
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    table = pd.read_csv("reports/metrics.csv")
    scores = {}
    for name in ["bert", "tfidf"]:
        p = observed[[f"{name}_{label}" for label in CLASSES]].to_numpy()
        scores[name] = p
        assert observed[name].tolist() == [CLASSES[i] for i in p.argmax(1)]
        for row in table[table.model.eq(name)].itertuples():
            take = (
                observed.slice.eq(row.subset)
                if row.subset != "overall"
                else np.ones(len(y), dtype=bool)
            )
            for k, v in metrics(y[take], p[take]).items():
                assert getattr(row, k) == pytest.approx(v, abs=1e-5)
        for row in (
            pd.read_csv("reports/coverage.csv").query("model == @name").itertuples()
        ):
            kept = p.max(1) >= row.threshold
            assert kept.sum() == row.accepted
            assert (p.argmax(1)[kept] != y[kept]).sum() == row.wrong
    interval = paired_interval(y, scores["bert"], scores["tfidf"], observed.family)
    assert interval == pytest.approx(
        json.loads(Path("reports/paired.json").read_text())
    )
