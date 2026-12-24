"""An actual train/save/load round trip, without a network or a trained artifact."""

import json
import os
import subprocess
import sys
import pytest
from transformers import BertModel, BertConfig, BertTokenizerFast
from src.predict import SentimentPredictor
from src.train import EarlyStopping
from src.reviews import CLASSES


def test_cli_never_fakes_confidence(tmp_path):
    cmd = [
        sys.executable,
        "predict.py",
        "--model-path",
        str(tmp_path),
        "--text",
        "good",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode != 0
    assert "Missing model bundle" in result.stderr and not result.stdout


def test_improvement_resets_patience():
    stop = EarlyStopping(patience=2)
    assert [stop(n) for n in [1, 0.6, 0.7, 0.5, 0.5, 0.5]] == [False] * 5 + [True]


def test_local_train_to_inference(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    vocab = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "the",
        "speaker",
        "is",
        "excellent",
        "terrible",
        "black",
        ".",
    ]
    (base / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf8")
    BertTokenizerFast(vocab_file=str(base / "vocab.txt")).save_pretrained(base)
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
    )
    BertModel(config).save_pretrained(base)
    bundle, report = tmp_path / "trained", tmp_path / "report"
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    subprocess.run(
        [
            sys.executable,
            "train.py",
            "--model-name",
            str(base),
            "--epochs",
            "1",
            "--output-dir",
            str(bundle),
            "--report-dir",
            str(report),
        ],
        env=env,
        check=True,
    )
    assert (report / "metrics.csv").is_file()
    assert (bundle / "model.safetensors").is_file()
    model = SentimentPredictor(bundle)
    with pytest.raises(ValueError):
        model.scores([" "])
    batch = model.predict_batch(["The speaker is black.", "The speaker is terrible."])
    for record in batch:
        assert record["sentiment"] in CLASSES
        assert sum(record["probabilities"].values()) == pytest.approx(1)
        assert record["confidence"] == max(record["probabilities"].values())
    path = bundle / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["classes"].reverse()
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="label order"):
        SentimentPredictor(bundle)
