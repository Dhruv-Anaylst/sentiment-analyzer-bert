"""Compare classifiers on paired held-out reviews and quantify family-level uncertainty."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
from sklearn.pipeline import make_pipeline
from src.reviews import CLASSES


def metrics(y, prob):
    y, p = np.asarray(y), np.asarray(prob, dtype=float)
    if (
        len(y) == 0
        or p.shape != (len(y), 3)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(axis=1), 1)
    ):
        raise ValueError("Expected a nonempty probability matrix with three classes")
    p = p / p.sum(axis=1, keepdims=True)
    hat = p.argmax(axis=1)
    return dict(
        n=len(y),
        accuracy=np.mean(hat == y),
        macro_f1=f1_score(y, hat, average="macro", labels=[0, 1, 2], zero_division=0),
        log_loss=log_loss(y, p, labels=[0, 1, 2]),
        brier=np.mean(((p - np.eye(3)[y]) ** 2).sum(axis=1)),
        mean_confidence=p.max(axis=1).mean(),
    )


def paired_interval(y, a, b, group, seed=42):
    """Bootstrap paired accuracy differences with entire matched triples as units."""
    rng = np.random.default_rng(seed)
    diff = (a.argmax(1) == y).astype(int) - (b.argmax(1) == y).astype(int)
    group = np.asarray(group)
    clusters = [diff[group == g] for g in sorted(set(group))]
    totals = np.array([values.sum() for values in clusters])
    counts = np.array([len(values) for values in clusters])
    picks = rng.integers(0, len(clusters), size=(5000, len(clusters)))
    boot = totals[picks].sum(1) / counts[picks].sum(1)
    return dict(
        groups=len(clusters),
        delta=diff.mean(),
        low=np.quantile(boot, 0.025),
        high=np.quantile(boot, 0.975),
        bert_only=int((diff > 0).sum()),
        linear_only=int((diff < 0).sum()),
    )


def baseline(train, test):
    pipeline = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(C=3, max_iter=500, random_state=42),
    )
    pipeline.fit([r["text"] for r in train], [CLASSES.index(r["label"]) for r in train])
    return pipeline.predict_proba([r["text"] for r in test])


def compare(bundle, parts, out):
    from src.predict import SentimentPredictor

    predictor = SentimentPredictor(bundle)
    rows = parts["test"]
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    scores = np.vstack(
        [
            predictor.scores([r["text"] for r in rows[j : j + 32]])
            for j in range(0, len(rows), 32)
        ]
    )
    linear = baseline(parts["train"], rows)
    save(rows, y, scores, linear, out)


def save(rows, y, scores, linear, out):
    out = Path(out)
    groups = np.array([r["slice"] for r in rows])
    records = pd.DataFrame(
        [{k: r[k] for k in ("id", "slice", "family", "label")} for r in rows]
    )
    results, coverage = [], []
    for name, p in (("tfidf", linear), ("bert", scores)):
        records[name] = [CLASSES[x] for x in p.argmax(1)]
        for i, label in enumerate(CLASSES):
            records[name + "_" + label] = p[:, i]
        for group in ["overall", *sorted(set(groups))]:
            mask = (
                groups == group
                if group != "overall"
                else np.ones(len(rows), dtype=bool)
            )
            results.append(dict(model=name, subset=group, **metrics(y[mask], p[mask])))
        for cutoff in (0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
            kept = p.max(1) >= cutoff
            coverage.append(
                dict(
                    model=name,
                    threshold=cutoff,
                    accepted=int(kept.sum()),
                    wrong=int(((p.argmax(1) != y) & kept).sum()),
                    coverage=kept.mean(),
                    accuracy=(p.argmax(1)[kept] == y[kept]).mean()
                    if kept.any()
                    else None,
                )
            )
    records.to_csv(
        out / "predictions.csv", index=False, float_format="%.8f", lineterminator="\n"
    )
    for name, table in (("metrics", results), ("coverage", coverage)):
        pd.DataFrame(table).to_csv(
            out / f"{name}.csv", index=False, float_format="%.5f", lineterminator="\n"
        )
    interval = paired_interval(y, scores, linear, records.family)
    (out / "paired.json").write_text(
        json.dumps(interval, indent=2) + "\n", encoding="utf8"
    )
    print(pd.DataFrame(results).round(3).to_string(index=False))
    print(interval)
