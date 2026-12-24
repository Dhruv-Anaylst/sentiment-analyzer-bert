"""Run local inference from a self-contained tokenizer and safetensors bundle."""

import json
from pathlib import Path

import torch
from transformers import BertTokenizerFast, BertConfig
from safetensors.torch import load_file

from src.model import SentimentClassifier
from src.reviews import CLASSES


class SentimentPredictor:
    def __init__(self, model_path, device="cpu"):
        path = Path(model_path)
        for name in (
            "metadata.json",
            "config.json",
            "model.safetensors",
            "tokenizer.json",
        ):
            if not (path / name).is_file():
                raise FileNotFoundError(
                    f"Missing {name} in {path}. Run train.py first."
                )
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf8"))
        if metadata["classes"] != CLASSES:
            raise ValueError("Unexpected label order")
        self.max_len = metadata["max_len"]
        self.device = device
        self.tokenizer = BertTokenizerFast.from_pretrained(path, local_files_only=True)
        config = BertConfig.from_pretrained(path, local_files_only=True)
        self.model = SentimentClassifier(config=config)
        self.model.load_state_dict(load_file(path / "model.safetensors", device="cpu"))
        self.model.to(device).eval()

    @torch.inference_mode()
    def scores(self, texts):
        if not texts or any(not t.strip() for t in texts):
            raise ValueError("Provide nonempty review text")
        inputs = self.tokenizer(
            texts,
            truncation=True,
            max_length=self.max_len,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        logits = self.model(inputs.input_ids, inputs.attention_mask)
        return logits.softmax(dim=1).cpu().numpy()

    def predict_batch(self, texts):
        results = []
        for text, p in zip(texts, self.scores(texts), strict=True):
            results.append(
                {
                    "text": text,
                    "sentiment": CLASSES[p.argmax()],
                    "confidence": float(p.max()),
                    "probabilities": dict(zip(CLASSES, map(float, p))),
                }
            )
        return results

    def predict(self, text):
        return self.predict_batch([text])[0]
