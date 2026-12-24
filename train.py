"""Train a three-way BERT classifier and evaluate the best validation checkpoint."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from transformers import BertTokenizerFast

from src.dataset import SentimentDataset
from src.model import SentimentClassifier
from src.reviews import load_reviews, CLASSES
from src.train import train_model
from src.utils import set_seed


def main():
    settings = yaml.safe_load(
        Path("config/training_config.yaml").read_text(encoding="utf8")
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("examples/reviews.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/review"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    parser.add_argument(
        "--model-name", help="Override default with a local path or Hub model"
    )
    parser.add_argument(
        "--revision", help="Commit ID for an alternative remote checkpoint"
    )
    for key in ("epochs", "batch_size", "max_len", "learning_rate", "seed", "patience"):
        parser.add_argument(
            "--" + key.replace("_", "-"),
            type=type(settings[key]),
            default=settings[key],
        )
    args = parser.parse_args()
    if (
        min(args.epochs, args.batch_size, args.patience) < 1
        or not 0 < args.learning_rate < 1
    ):
        parser.error(
            "Need positive epochs, patience, batch size and a learning rate below 1"
        )
    model_name = args.model_name or settings["model"]
    rev = args.revision if args.model_name else settings["revision"]
    if not Path(model_name).is_dir() and not rev:
        parser.error("Supply a revision with an alternative Hub model.")
    set_seed(args.seed)
    torch.set_num_threads(2)
    parts = load_reviews(args.input)
    tokenizer = BertTokenizerFast.from_pretrained(model_name, revision=rev)
    model = SentimentClassifier(model_name=model_name, revision=rev)
    if not 4 <= args.max_len <= model.bert.config.max_position_embeddings:
        parser.error("Invalid sequence length for encoder")

    def loader(part):
        rows = parts[part]
        dataset = SentimentDataset(
            [r["text"] for r in rows],
            [CLASSES.index(r["label"]) for r in rows],
            tokenizer,
            args.max_len,
        )
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=part == "train")

    history = train_model(
        model,
        loader("train"),
        loader("validation"),
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        patience=args.patience,
        checkpoint_dir=args.output_dir,
        device=torch.device("cpu"),
    )
    best = history["val_loss"].index(min(history["val_loss"])) + 1
    tokenizer.save_pretrained(args.output_dir)
    model.bert.config.save_pretrained(args.output_dir)
    metadata = {
        "classes": CLASSES,
        "max_len": args.max_len,
        "best_epoch": best,
        "source": model_name if not Path(model_name).is_dir() else "local",
        "revision": rev,
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf8"
    )
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf8"
    )
    print("Saved validation winner from epoch", best)
    from src.analysis import compare

    compare(args.output_dir, parts, args.report_dir)


if __name__ == "__main__":
    main()
