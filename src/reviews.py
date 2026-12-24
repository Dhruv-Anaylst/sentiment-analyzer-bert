"""Validate preassigned splits before tokenization or vocabulary fitting."""

import csv
from pathlib import Path
import re
import unicodedata

CLASSES = ["negative", "neutral", "positive"]


def load_reviews(path):
    parts = {"train": [], "validation": [], "test": []}
    ids, seen, groups = set(), {}, {}
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        if reader.fieldnames != ["id", "split", "label", "slice", "family", "text"]:
            raise ValueError("Expected id,split,label,slice,family,text")
        for row in reader:
            if None in row or any(not (s or "").strip() for s in row.values()):
                raise ValueError(f"Incomplete row at {reader.line_num}")
            key, split, label = row["id"], row["split"], row["label"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key in ids:
                raise ValueError(f"Duplicate or invalid identifier {key}")
            ids.add(key)
            if label not in CLASSES or split not in parts:
                raise ValueError(f"Unexpected class or partition at {key}")
            clean = " ".join(
                unicodedata.normalize("NFKC", row["text"]).casefold().split()
            )
            if clean in seen:
                raise ValueError(f"Repeated review {seen[clean]} / {key}")
            if groups.setdefault(row["family"], split) != split:
                raise ValueError(f"Family shared across splits at {key}")
            if not re.fullmatch(r"[A-Za-z0-9_-]+", row["slice"]):
                raise ValueError(f"Invalid slice at {key}")
            seen[clean] = key
            parts[split].append(row)
    for split, rows in parts.items():
        if {r["label"] for r in rows} != set(CLASSES):
            raise ValueError(f"Need all three classes in {split}")
    return parts
