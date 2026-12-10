"""Reproduce the v4 iamb/trochee quatrain corpus and its immutable provenance."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import groupby
import json
import math
import multiprocessing
from pathlib import Path
import re
import zipfile

from prepare_poetree import DOI, MD5, URL, ROOT, WORD, VOWELS, archive, deduplicate, dump, file_hash, load, stable
from poetry_rl.prosody import analyse, make_accentizer

WORK = ROOT / "artifacts" / "poetree-v4-prep"
DEST = ROOT / "data" / "poetree-v4"
CELLS = [(metre, scheme) for metre in ("ямб", "хорей") for scheme in ("ABAB", "AABB", "ABBA")]
SHARD_SIZE = 256
ENGINE = None


def priority(row):
    """Send complete poems and syntactically finished stanzas to readers first."""
    poem = row["poem"]
    letters = WORD.search(poem)
    complete = poem.rstrip('»”"\')').endswith((".", "!", "?", "…"))
    return (not row["whole_poem"], not complete, not (letters and letters[0][0].isupper()), stable(row["id"]))


def extract(record):
    author = record.get("author") or {}
    if record.get("duplicate") or not isinstance(author, dict):
        return
    name = author.get("name")
    if not name or name.strip().casefold() in {"anonymous", "unknown", "anonim"}:
        return
    author_id = str(author.get("wiki") or (f"viaf:{author['viaf']}" if author.get("viaf") else "name:" + name))
    split = "validation" if int(stable(author_id)[:8], 16) % 8 == 0 else "train"
    body = record["body"]
    used = set()
    for sid, group in groupby(body, key=lambda l: l.get("stanza_id")):
        lines = list(group)
        if sid is None or sid in used:
            continue
        used.add(sid)
        if len(lines) != 4 or any(l.get("part") for l in lines):
            continue
        texts = [l["text"].strip() for l in lines]
        if len(set(texts)) != 4 or any(not l or "\n" in l or
                not 4 <= len(VOWELS.findall(l)) <= 19 or
                re.search(r"[\d\[\]<>_*{}=/]|\.{5,}", l) or
                any(c.isalpha() and not WORD.fullmatch(c) for c in l) for l in texts):
            continue
        yield {"id": f"pt4-{record['id']}-{sid}", "source_id": record["id"], "stanza_id": sid,
               "author_id": author_id, "author": name, "year_created": record.get("year_created"),
               "title": record.get("title"), "whole_poem": len(body) == 4,
               "split": split, "poem": "\n".join(texts)}


def inventory():
    rows = []
    with zipfile.ZipFile(archive(ROOT / "artifacts" / "poetree-prep")) as z:
        for name in sorted(z.namelist()):
            if name.startswith("ru/") and name.endswith(".json"):
                rows.extend(extract(json.loads(z.read(name))))
    # Validation takes precedence even for reprints attributed to different authors.
    rows.sort(key=lambda r: (r["split"] != "validation", priority(r)))
    rows = deduplicate(rows)
    rows.sort(key=priority)
    dump(WORK / "candidates.jsonl", rows)
    print("Candidate inventory", Counter(r["split"] for r in rows), flush=True)


def analyse_shard(task):
    index, rows = task
    out = WORK / "scored" / f"{index:04d}.jsonl"
    if out.exists():
        return index
    qualified = []
    for row in rows:
        m, h, _, details = analyse(row["poem"], ENGINE)
        pair_scores = [p["score"] for p in details["rhyme_pairs"][0]]
        metre, scheme = details["metre"], details["schemes"][0]
        if (metre, scheme) in CELLS and m >= .60 and len(pair_scores) == 2 and min(pair_scores) >= .50:
            qualified.append({**row, "metre": metre, "scheme": scheme, "metre_score": round(m, 8),
                              "rhyme_score": round(h, 8), "pair_scores": [round(x, 8) for x in pair_scores]})
    dump(out, qualified)
    return index


def score(workers):
    global ENGINE
    rows = load(WORK / "candidates.jsonl")
    tasks = [(i // SHARD_SIZE, rows[i:i + SHARD_SIZE]) for i in range(0, len(rows), SHARD_SIZE)]
    stamp = {"candidate_sha256": file_hash(WORK / "candidates.jsonl"), "shard_size": SHARD_SIZE,
             "accentuator_revision": "b78ae5ea1e62beaf138bed1865cd8c3b0b5ca855"}
    cache = WORK / "score-input.json"
    if cache.exists() and json.loads(cache.read_text()) != stamp:
        raise ValueError(f"Different source inventory in {WORK}")
    cache.write_text(json.dumps(stamp, indent=2) + "\n")
    ENGINE = make_accentizer()
    # Fork after loading the read-only stress dictionaries to share their RAM on Linux/WSL.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for idx in pool.map(analyse_shard, tasks):
            if (idx + 1) % 20 == 0:
                print(f"Scored {idx + 1}/{len(tasks)} shards", flush=True)


TOPIC_CAP = dict(zip(CELLS, (2600, 700, 850, 1700, 700, 400), strict=True))


def quotas(counts, n):
    """Integer sqrt-frequency apportionment, capped by actual availability."""
    if n > sum(counts.values()) or not all(counts.get(c, 0) > 0 for c in CELLS):
        raise ValueError(f"Cannot allocate {n} instances from {counts}")
    low, high = 0., float(n)
    for _ in range(64):
        scale = (low + high) / 2
        if sum(min(counts[c], scale * math.sqrt(counts[c])) for c in CELLS) < n:
            low = scale
        else:
            high = scale
    targets = {c: min(counts[c], high * math.sqrt(counts[c])) for c in CELLS}
    out = {c: int(targets[c]) for c in CELLS}
    by_remainder = sorted((c for c in CELLS if out[c] < counts[c]),
                          key=lambda c: (out[c] - targets[c], c))
    for c in by_remainder[:n - sum(out.values())]:
        out[c] += 1
    if sum(out.values()) != n:
        raise ArithmeticError("Rounding did not produce the requested sample size")
    return out


def _grouped(only_complete=True):
    paths = sorted((WORK / "scored").glob("*.jsonl"))
    if only_complete:
        with (WORK / "candidates.jsonl").open() as f:
            n_shards = (sum(1 for _ in f) + SHARD_SIZE - 1) // SHARD_SIZE
        if len(paths) != n_shards:
            raise ValueError(f"Have {len(paths)}/{n_shards} scored shards")
    groups = defaultdict(list)
    for i, p in enumerate(paths):
        if p.name != f"{i:04d}.jsonl":
            if only_complete:
                raise ValueError(f"Missing scored shard {i}")
            break
        for r in load(p):
            groups[r["split"], (r["metre"], r["scheme"])].append(r)
    return groups


def select(preview=False):
    groups = _grouped(not preview)
    report = {}
    for split in ("train", "validation"):
        counts = {c: len(groups[split, c]) for c in CELLS}
        n = 32000 if split == "train" else 128
        counts_form = counts if preview else quotas(counts, n)
        forms, candidates = [], []
        for c in CELLS:
            bucket = groups[split, c]
            # Sorted by whole poem and stanza completion during inventory. The prefix is
            # fixed across resumptions, so annotation may start while prosody is processing.
            topic_n = min(counts_form[c], TOPIC_CAP[c]) if split == "train" else counts_form[c]
            pool = bucket[:topic_n]
            chosen = (pool + sorted(bucket[len(pool):], key=lambda r: stable(r["id"])))[:counts_form[c]]
            forms.extend(chosen)
            candidates.extend(bucket if split == "validation" else (pool if preview else chosen))
        candidates.sort(key=priority)
        dump(WORK / f"topic-pool-{split}.jsonl", candidates)
        if preview:
            print(split, "current candidate pool", len(candidates), flush=True)
            continue
        themed_val = DEST / "topic" / "validation.jsonl"
        if split == "validation" and themed_val.exists():
            index = {r["id"]: r for r in candidates}
            forms = [index[r["id"]] for r in load(themed_val)]
            counts_form = Counter((r["metre"], r["scheme"]) for r in forms)
        else:
            forms.sort(key=lambda r: stable(r["id"]))
        dump(DEST / "form" / f"{split}.jsonl", forms)
        report[split] = {"qualified": {"/".join(c): counts[c] for c in CELLS},
                         "form_selected": {"/".join(c): counts_form[c] for c in CELLS}}
        print(split, report[split], "topic candidates", len(candidates), flush=True)
    if not preview:
        (WORK / "inventory.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


def verified_topic(item, row):
    author, review = item["author"], item["review"]
    poem_hash = hashlib.sha256(row["poem"].encode("utf-8")).hexdigest()
    if (item["id"] != row["id"] or item["split"] != row["split"] or
            review["id"] != row["id"] or author["id"] != row["id"] or
            not author["topic"] or author["topic"] != review["topic"] or
            review["accept"] is not True or not author["agent"] or not review["agent"] or
            author["agent"] == review["agent"] or
            author["poem_sha256"] != poem_hash or review["poem_sha256"] != poem_hash):
        raise ValueError(f"Unmatched author and independent review for {row['id']}")
    return author["topic"]


def replay_topics():
    """Rebuild the thematic JSONL from the distributed independent verdicts."""
    ledger = load(DEST / "topic" / "annotations.jsonl")
    for split, expected in (("train", 4800), ("validation", 128)):
        base = (DEST / "form" / "train.jsonl" if split == "train" else WORK / "topic-pool-validation.jsonl")
        source = {r["id"]: r for r in load(base)}
        selected = []
        for item in (item for item in ledger if item["split"] == split):
            row = source[item["id"]]
            selected.append({**row, "topic": verified_topic(item, row)})
        if len(selected) != expected or len({r["id"] for r in selected}) != expected:
            raise ValueError(f"Invalid number of accepted {split} records")
        dump(DEST / "topic" / f"{split}.jsonl", selected)


def finalize():
    edition = json.loads((ROOT / "data" / "poetree-v3" / "manifest.json").read_text())
    form_train = load(DEST / "form" / "train.jsonl")
    val_pool = {r["id"]: r for r in load(WORK / "topic-pool-validation.jsonl")}
    topic_val = load(DEST / "topic" / "validation.jsonl")
    if len(topic_val) != 128:
        raise ValueError("Expected 128 reviewed validation topics")
    dump(DEST / "form" / "validation.jsonl", (val_pool[r["id"]] for r in topic_val))
    splits = {}
    for stage in ("form", "topic"):
        splits[stage] = {}
        datasets = {}
        for split, expected in (("train", 32000 if stage == "form" else 4800), ("validation", 128)):
            path = DEST / stage / f"{split}.jsonl"
            rows = load(path)
            if len(rows) != expected or len({r["id"] for r in rows}) != expected:
                raise ValueError(f"Invalid record counts in {path}")
            if stage == "topic":
                reference = {r["id"]: r for r in (form_train if split == "train" else val_pool.values())}
                if any(not r.get("topic") or r["id"] not in reference or
                       any(r[k] != reference[r["id"]][k] for k in
                           ("poem", "metre", "scheme", "author_id", "source_id", "stanza_id")) for r in rows):
                    raise ValueError(f"Topic records are not a subset of the original form data: {path}")
            author_ids = {r["author_id"] for r in rows}
            datasets[split] = author_ids
            counts = Counter((r["metre"], r["scheme"]) for r in rows)
            if set(counts) != set(CELLS):
                raise ValueError(f"Missing form in {path}")
            splits[stage][split] = {"poems": len(rows), "authors": len(author_ids), "sha256": file_hash(path),
                                    "forms": {"/".join(c): counts[c] for c in CELLS}}
        if datasets["train"] & datasets["validation"]:
            raise ValueError("Authors leak between splits")
    inventory_counts = json.loads((WORK / "inventory.json").read_text())
    manifest = {
        "source_doi": DOI, "source_version": "0.0.2", "archive_url": URL, "archive_md5": MD5,
        "language_license": "CC-BY-SA-4.0", "splits": splits,
        "qualification": {"metre_score_min": 0.60, "both_pairs_min": 0.50,
                          "accentuator_revision": json.loads((WORK / "score-input.json").read_text())["accentuator_revision"],
                          "deduplicate": {"shingle_words": 4, "jaccard": 0.60, "containment": 0.80},
                          "eligible_train": inventory_counts["train"]["qualified"],
                          "eligible_validation": inventory_counts["validation"]["qualified"]},
        "topic_annotation_sha256": file_hash(DEST / "topic" / "annotations.jsonl"),
        "topic_protocol_sha256": file_hash(DEST / "topic" / "annotation-protocol.json"),
        "grpo": {**edition["grpo"], "train_file": "../poetree-v3/grpo-train.jsonl"},
    }
    path = DEST / "manifest.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def audit():
    """Verify all published texts against the archive without a GPU or a model download."""
    manifest = json.loads((DEST / "manifest.json").read_text())
    ledger = load(DEST / "topic" / "annotations.jsonl")
    annotations = {r["id"]: r for r in ledger}
    if len(ledger) != len(annotations):
        raise ValueError("Duplicate stanza in the review ledger")
    by_source = defaultdict(dict)
    heldout_authors = set()
    for split in ("validation", "train"):
        form = DEST / "form" / f"{split}.jsonl"
        topic = DEST / "topic" / f"{split}.jsonl"
        for stage, path in (("form", form), ("topic", topic)):
            if file_hash(path) != manifest["splits"][stage][split]["sha256"]:
                raise ValueError(f"Hash mismatch for {path}")
        form_rows = {r["id"]: r for r in load(form)}
        for r in form_rows.values():
            if not (r["split"] == split and (r["metre"], r["scheme"]) in CELLS and
                    r["metre_score"] >= .60 and len(r["pair_scores"]) == 2 and min(r["pair_scores"]) >= .50):
                raise ValueError(f"Malformed form record {r['id']}")
            if split == "validation":
                heldout_authors.add(r["author_id"])
            elif r["author_id"] in heldout_authors:
                raise ValueError(f"Author crosses train/validation: {r['author_id']}")
            source = by_source[r["source_id"]]
            if r["id"] in source:
                raise ValueError(f"Duplicate stanza {r['id']}")
            source[r["id"]] = r
        for r in load(topic):
            if not r["topic"] or form_rows.get(r["id"]) != {k: v for k, v in r.items() if k != "topic"}:
                raise ValueError(f"Topic refers to a different source record: {r['id']}")
            if verified_topic(annotations.pop(r["id"]), r) != r["topic"]:
                raise ValueError(f"Published topic differs from its review: {r['id']}")
    if annotations:
        raise ValueError("The ledger contains annotations outside the published splits")
    grpo = manifest["grpo"]
    if file_hash(DEST / grpo["train_file"]) != grpo["sha256"]:
        raise ValueError("GRPO training topics differ from the frozen edition")
    if file_hash(DEST / "topic" / "annotations.jsonl") != manifest["topic_annotation_sha256"]:
        raise ValueError("Topic annotation ledger digest differs from the publication")
    if file_hash(DEST / "topic" / "annotation-protocol.json") != manifest["topic_protocol_sha256"]:
        raise ValueError("Topic annotation protocol digest differs from the publication")
    with zipfile.ZipFile(archive(ROOT / "artifacts" / "poetree-prep")) as z:
        for source_id, selected in by_source.items():
            original = {r["id"]: r for r in extract(json.loads(z.read(f"ru/{source_id}.json")))}
            for id_, row in selected.items():
                if id_ not in original or any(row[k] != v for k, v in original[id_].items()):
                    raise ValueError(f"Attribution/text differs from original for {id_}")
    print("Verified", sum(map(len, by_source.values())), "unique source stanzas", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inventory", "score", "preview", "select", "finalize", "prepare", "audit", "replay-topics"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    WORK.mkdir(exist_ok=True, parents=True)
    if args.action == "inventory" or (args.action == "prepare" and not (WORK / "candidates.jsonl").exists()):
        inventory()
    if args.action in ("score", "prepare"):
        score(args.workers)
    if args.action in ("preview", "select", "prepare"):
        select(args.action == "preview")
    if args.action == "finalize":
        finalize()
    if args.action == "audit":
        audit()
    if args.action == "replay-topics":
        replay_topics()
