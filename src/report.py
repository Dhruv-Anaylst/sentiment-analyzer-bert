"""Render the published evaluation from tables alone."""

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix
from src.reviews import CLASSES

INK, MUTED, TEAL, ORANGE, BG = "#122e47", "#50677a", "#006e69", "#b54a27", "#f8fafc"


def canvas(title, subtitle):
    f = plt.figure(figsize=(12, 6.6), facecolor=BG)
    for y, text, size, color, weight in [
        (0.91, "LANGUAGE LAB    /    REVIEW CLASSIFICATION", 10, TEAL, "bold"),
        (0.835, title, 22, INK, "bold"),
        (0.78, subtitle, 11, MUTED, "normal"),
    ]:
        f.text(0.055, y, text, fontsize=size, color=color, weight=weight)
    return f


def panel(f, rect, title):
    ax = f.add_axes(rect, facecolor="none")
    ax.set_title(title, loc="left", color=INK, fontsize=13, weight="bold", pad=15)
    ax.tick_params(colors=MUTED, length=0, pad=7)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    return ax


def save(f, path, footnote):
    f.text(0.055, 0.048, footnote, color=MUTED, fontsize=10)
    f.savefig(path, dpi=140, facecolor=BG)
    plt.close(f)


def render(path):
    dest = path / "figures"
    dest.mkdir(exist_ok=True)
    data = pd.read_csv(path / "predictions.csv")
    metrics = pd.read_csv(path / "metrics.csv")
    f = canvas(
        "Which labels get confused?",
        f"{len(data)} held-out reviews   /   Rows show the assigned label. Columns show the model prediction.",
    )
    cmap = LinearSegmentedColormap.from_list("count", ["#e6efef", "#70c4b8", TEAL])
    scale = int(data.label.value_counts().max())
    for x, model, name in [
        (0.078, "tfidf", "TF–IDF + logistic regression"),
        (0.56, "bert", "Fine-tuned BERT"),
    ]:
        cm = confusion_matrix(data.label, data[model], labels=CLASSES)
        ax = panel(f, [x, 0.204, 0.39, 0.45], name)
        ax.imshow(cm, cmap=cmap, vmin=0, vmax=scale, aspect="auto")
        ax.set_xticks(range(3), [v.title() for v in CLASSES])
        ax.set_yticks(range(3), [v.title() for v in CLASSES])
        for (i, j), n in np.ndenumerate(cm):
            ax.text(
                j,
                i,
                str(n),
                ha="center",
                va="center",
                fontsize=17,
                weight="bold",
                color="white" if n > 0.68 * scale else INK,
            )
        ax.set_xlabel(
            f"{cm.trace()} of {cm.sum()} correct",
            color=TEAL,
            labelpad=10,
            weight="bold",
        )
    save(
        f,
        dest / "confusion.png",
        "Counts use identical test rows. Darker cells contain more examples. Diagonal cells count correct predictions.",
    )

    h = json.loads((path / "history.json").read_text(encoding="utf8"))
    c = pd.read_csv(path / "coverage.csv").query("model == 'bert'")
    f = canvas(
        "When should a reviewer step in?",
        "Left shows the fraction classified correctly. Right shows how a confidence rule changes the review queue.",
    )
    ax = panel(f, [0.13, 0.23, 0.31, 0.40], "Accuracy by language pattern")
    subsets = metrics.query("model == 'bert'").sort_values("accuracy").subset.tolist()
    y = np.arange(len(subsets))
    for model, offset, color, title in [
        ("tfidf", -0.16, INK, "TF–IDF"),
        ("bert", 0.16, TEAL, "BERT"),
    ]:
        v = metrics.query("model == @model").set_index("subset").loc[subsets].accuracy
        ax.barh(y + offset, v, height=0.265, color=color, label=title)
        for i, n in enumerate(v):
            ax.text(
                n + 0.018,
                i + offset,
                f"{n:.1%}",
                va="center",
                color=color,
                weight="bold",
                fontsize=9,
            )
    ax.set_yticks(y, [s.title() for s in subsets])
    ax.set_xlim(0, 1.18)
    ax.set_xticks([])
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.04), frameon=False, ncol=2)
    ax = panel(f, [0.555, 0.23, 0.39, 0.40], "BERT outcomes by minimum score")
    left = np.zeros(len(c))
    for n, color, label in [
        (c.accepted - c.wrong, TEAL, "Correct"),
        (c.wrong, ORANGE, "Wrong"),
        (len(data) - c.accepted, "#dce5eb", "Review"),
    ]:
        bars = ax.barh(
            range(len(c)), n, left=left, color=color, height=0.67, label=label
        )
        ax.bar_label(
            bars,
            labels=[str(int(j)) if j >= 4 else "" for j in n],
            label_type="center",
            color=INK if label == "Review" else "white",
            fontsize=9,
            weight="bold",
        )
        left += n.to_numpy()
    ax.set_yticks(range(len(c)), [f"{v:.0%}" for v in c.threshold])
    ax.set_xticks([])
    ax.set_xlim(0, len(data))
    ax.invert_yaxis()
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.04), frameon=False, ncol=3)
    best = np.argmin(h["val_loss"]) + 1
    save(
        f,
        dest / "review.png",
        f"Checkpoint selected by validation loss at epoch {best}. Thresholds illustrate workload on the test set. Small segments under four are unlabeled.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=Path("reports"))
    render(parser.parse_args().path)
