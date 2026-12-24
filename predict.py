"""Classify one or more texts using a local trained classifier."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", action="append", required=True)
    parser.add_argument("--model-path", type=Path, default=Path("models/review"))
    args = parser.parse_args()
    if not (args.model_path / "metadata.json").exists():
        parser.error("Missing model bundle. Run python train.py first.")
    from src.predict import SentimentPredictor

    predictor = SentimentPredictor(args.model_path)
    print(json.dumps(predictor.predict_batch(args.text), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
