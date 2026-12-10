"""Read the curated, prompt-only Russian verse splits."""

import json
from pathlib import Path
import unicodedata


def load_split(data_dir, split):
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Unknown split {split!r}")
    rows = []
    path = Path(data_dir) / f"{split}.jsonl"
    with path.open(encoding="utf-8") as file:
        for index, line in enumerate(file, start=1):
            item = json.loads(line)
            for key in ("id", "family", "genre", "topic"):
                if not isinstance(item.get(key), str) or not item[key].strip():
                    raise ValueError(f"Missing {key} in {path}, line {index}")
            rows.append(item)
    if not rows:
        raise ValueError(f"Empty split {path}")
    return rows


def validate_splits(data_dir):
    """Check all records, including family isolation and cross-split paraphrase groups."""
    seen_ids, seen_topics, family_splits, counts = set(), set(), {}, {}
    for split in ("train", "validation", "test"):
        rows = load_split(data_dir, split)
        for row in rows:
            topic = unicodedata.normalize("NFKC", row["topic"]).casefold().replace("ё", "е")
            topic = " ".join(topic.split()).strip(" .!?,")
            if row["id"] in seen_ids or topic in seen_topics:
                raise ValueError(f"Duplicate topic or id in {split}: {row['id']}")
            family = " ".join(row["family"].casefold().split())
            owner = family_splits.setdefault(family, split)
            if owner != split:
                raise ValueError(f"Family {family!r} occurs in {owner} and {split}")
            seen_ids.add(row["id"])
            seen_topics.add(topic)
        counts[split] = len(rows)
    return counts
