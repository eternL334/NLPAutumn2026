"""Build and verify the versioned PoeTree SFT slice. Run from any directory."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import groupby
import json
from pathlib import Path
import re
import sys
import unicodedata
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from poetry_rl.models import QWEN_ID, QWEN_REVISION

WORK = ROOT / "artifacts" / "poetree-prep"
DEST = ROOT / "data" / "poetree"
DOI = "10.5281/zenodo.10907309"
URL = "https://zenodo.org/records/10907309/files/ru.zip?download=1"
MD5 = "b7964a83a441b7602ebd71210d5e1fec"
TARGET = {"train": 1200, "validation": 128}
WORD = re.compile(r"[а-яё]+", re.I)
VOWELS = re.compile("[аеёиоуыэюя]", re.I)
SCHEMES = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))


def stable(value):
    return hashlib.sha256(("poetree-ru-sft-1|" + value).encode()).hexdigest()


def tokens(text):
    return WORD.findall(unicodedata.normalize("NFC", text).casefold().replace("ё", "е"))


def dump(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(path)


def load(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def archive(work):
    path = work / "ru.zip"
    work.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temp = work / "ru.zip.part"
        with urlopen(URL, timeout=90) as response, temp.open("wb") as file:
            while chunk := response.read(1024 * 1024):
                file.write(chunk)
        with temp.open("rb") as file:
            if hashlib.file_digest(file, "md5").hexdigest() != MD5:
                raise ValueError(f"Incorrect official MD5 in {temp}")
        temp.replace(path)
    with path.open("rb") as file:
        if hashlib.file_digest(file, "md5").hexdigest() != MD5:
            raise ValueError(f"Incorrect official MD5 in {path}")
    return path


def rhyme_hint(a, b):
    # A cheap shortlist heuristic. Independent readers verify the poem and its rhymes.
    if a == b:
        return 0
    return next((n for n in (4, 3, 2, 1) if len(a) >= n and a[-n:] == b[-n:]), 0)


def extract(r):
    body = r["body"]
    if r.get("duplicate") or len(body) not in (4, 8, 12):
        return
    author = r.get("author") or {}
    if not isinstance(author, dict):  # Anthologies and joint works have multiple authors.
        return
    name = author.get("name")
    if not name or name.strip().casefold() in {"anonymous", "unknown", "anonim"}:
        return
    author_id = author.get("wiki") or (f"viaf:{author['viaf']}" if author.get("viaf") else "name:" + name)
    groups = []
    stanzas = set()
    for sid, group in groupby(body, key=lambda x: x.get("stanza_id")):
        lines = list(group)
        if sid is None or sid in stanzas or len(lines) != 4 or any(line.get("part") for line in lines):
            return
        stanzas.add(sid)
        texts = [line["text"].strip() for line in lines]
        if any(not t or "\n" in t or any(c.isalpha() and not WORD.fullmatch(c) for c in t)
               or re.search(r"[\d\[\]<>_*{}]|\.{5,}", t) for t in texts):
            return
        if any(not 4 <= len(VOWELS.findall(t)) <= 19 for t in texts):
            return
        groups.append(texts)
    poem = "\n\n".join("\n".join(lines) for lines in groups)
    if poem.rstrip('»”"’\')').endswith((",", ":", ";", "—")):
        return
    lines = [line for group in groups for line in group]
    if len(set(lines)) < .75 * len(lines):
        return
    ends = [[tokens(t)[-1] for t in g] for g in groups]
    rhymes = sum(max(sum(rhyme_hint(e[i], e[j]) for i, j in scheme) for scheme in SCHEMES)
                 for e in ends) / (2 * len(groups))
    syllables = [len(VOWELS.findall(t)) for t in lines]
    spread = sum(abs(a - b) for a, b in zip(syllables[2:], syllables[:-2])) / max(1, len(lines) - 2)
    return {"id": "pt-" + stable(r["id"])[:12], "source_id": r["id"], "author_id": str(author_id),
            "author": name, "title": r.get("title"), "year_created": r.get("year_created"),
            "source": r.get("source"), "poem": poem, "stanzas": len(groups),
            "priority": round(rhymes - 0.35 * spread, 4)}


def deduplicate(rows):
    # All texts share one index before splitting. Match near copies by four-word shingles.
    seen = defaultdict(list)
    signatures = []
    retained = []
    for row in rows:
        words = tokens(row["poem"])
        sig = set(zip(words, words[1:], words[2:], words[3:]))
        matches = Counter(i for gram in sig for i in seen[gram])
        if any(n / len(sig | signatures[i]) >= 0.60 or n / min(len(sig), len(signatures[i])) >= 0.80
               for i, n in matches.items()):
            continue
        idx = len(signatures)
        signatures.append(sig)
        for gram in sig:
            seen[gram].append(idx)
        retained.append(row)
    return retained


def prepare(work, shard_size):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(QWEN_ID, revision=QWEN_REVISION)
    if shard_size < 1:
        raise ValueError("shard size must be positive")
    with zipfile.ZipFile(archive(work)) as z:
        records = []
        for name in z.namelist():
            if name.startswith("ru/") and name.endswith(".json"):
                row = extract(json.loads(z.read(name)))
                if row:
                    records.append(row)
    for i in range(0, len(records), 128):
        chunk = records[i:i + 128]
        ids = tok([r["poem"] for r in chunk], add_special_tokens=False)["input_ids"]
        for r, seq in zip(chunk, ids, strict=True):
            r["completion_tokens"] = len(seq) + 1  # native EOS
    rows = deduplicate(sorted((r for r in records if r["completion_tokens"] <= 320),
                              key=lambda r: (-r["priority"], stable(r["id"]))))
    groups = defaultdict(list)
    for r in rows:
        # Split by stable author identity, not individual poem.
        split = "validation" if int(stable(r["author_id"])[:8], 16) % 8 == 0 else "train"
        groups[split, r["author_id"]].append(r)
    registry = []
    for split in TARGET:
        authors = sorted((a for (s, a) in groups if s == split), key=stable)
        # One good poem per author in each round. Prevent prolific authors from crowding the input.
        sequence = [groups[split, a][i] for i in range(max(len(groups[split, a]) for a in authors))
                    for a in authors if len(groups[split, a]) > i]
        for n, r in enumerate(sequence):
            r.update(split=split, order=n)
        registry.extend(sequence)
        if len(sequence) < TARGET[split]:
            raise ValueError(f"Only {len(sequence)} {split} candidates for {TARGET[split]} slots")
        for i in range(0, len(sequence), shard_size):
            dump(work / "candidates" / f"{split}-{i // shard_size:03d}.jsonl",
                 ({"id": r["id"], "poem": r["poem"]} for r in sequence[i:i + shard_size]))
        print(split, len(sequence), "candidates,", len(authors), "authors", flush=True)
    dump(work / "registry.jsonl", registry)


def annotations(directory):
    records = {}
    for path in sorted(directory.glob("*.jsonl")):
        for r in load(path):
            if r["id"] in records:
                raise ValueError(f"Duplicate annotation {r['id']} in {path}")
            records[r["id"]] = r
    return records


def annotation_history(work, dest):
    """Use a fresh author/reviewer exchange or replay the published decisions offline."""
    topics = annotations(work / "topics")
    if not topics:
        return {r["id"]: r["attempts"] for r in load(dest / "annotations.jsonl")}
    history = defaultdict(list)
    for dirname in ("", "-revised"):
        generated = topics if not dirname else annotations(work / ("topics" + dirname))
        reviewed = annotations(work / ("reviews" + dirname))
        if not reviewed.keys() <= generated.keys():
            raise ValueError(f"Unknown poem ID in reviews{dirname}")
        for id_, draft in generated.items():
            verdict = reviewed.get(id_)
            if verdict:
                if type(verdict.get("accept")) is not bool or not verdict.get("reason", "").strip():
                    raise ValueError(f"Invalid review for {id_}")
                if not ("topic" in verdict or "topic_sha256" in verdict):
                    raise ValueError(f"Review has no exact topic snapshot or digest for {id_}")
                if "topic" in verdict and verdict["topic"] != draft["topic"]:
                    raise ValueError(f"Review refers to a different topic for {id_}")
                digest = hashlib.sha256(draft["topic"].encode()).hexdigest()
                if "topic_sha256" in verdict and verdict["topic_sha256"] != digest:
                    raise ValueError(f"Review topic hash mismatch for {id_}")
            history[id_].append({"draft":draft, "review":verdict})
    return history


def blocked_topics(grpo_extra=None):
    paths = [ROOT / "data" / f"{name}.jsonl" for name in ("train", "validation", "test")]
    paths.append(grpo_extra if grpo_extra is not None else DEST / "grpo-extra.jsonl")
    return {tuple(tokens(r["topic"])) for p in paths for r in load(p) if "topic" in r}


def filter_reason(r, draft, used):
    topic = draft["topic"].strip()
    if draft.get("automatic_flag"):
        return "flagged_" + draft["automatic_flag"]
    if any("/" in line or "=" in line or len(line.splitlines()) != 1
           for stanza in r["poem"].split("\n\n") for line in stanza.split("\n")):
        return "ambiguous_line_break"
    ws = tuple(tokens(topic))
    if not 3 <= len(ws) <= 40 or len(topic.splitlines()) != 1:
        return "invalid_topic_length"
    if any(c.isalpha() and not WORD.fullmatch(c) for c in topic):
        return "invalid_topic_language"
    if re.match(r"^(тема\s*[:—]|стихотворение о\b|в этом тексте\b)", topic, re.I):
        return "annotation_preamble"
    if ws in used:
        return "duplicate_topic"
    for title in (r["title"] or "").split("|"):
        title_words = tuple(tokens(title))
        if ws == title_words or (len(title_words) >= 4 and
                any(ws[i:i + len(title_words)] == title_words for i in range(len(ws)))):
            return "copied_title"
    def fivegrams(seq):
        return set(zip(seq, seq[1:], seq[2:], seq[3:], seq[4:]))
    if fivegrams(ws) & fivegrams(tokens(r["poem"])):
        return "copied_five_words"
    return ""


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def independent_annotation(draft, review):
    author = draft.get("author", "").removeprefix("/root/").split("/")[0]
    reviewer = review.get("reviewer", "").removeprefix("/root/").split("/")[0]
    return bool(author and reviewer and author != reviewer)


def assemble(work, dest, *, targets=None, history=None, priority_ids=None, grpo_extra=None, exclusions=None):
    targets = TARGET if targets is None else targets
    registry = load(work / "registry.jsonl")
    if history is None:
        history = annotation_history(work, dest)
    if not history.keys() <= {r["id"] for r in registry}:
        raise ValueError("Annotation contains an unknown candidate ID")
    blocked = blocked_topics(grpo_extra)
    used = blocked.copy()
    parts, publication = {k: [] for k in targets}, []
    eligible = defaultdict(list)
    source_fields = ("id", "source_id", "author_id", "author", "title", "year_created", "source",
                     "poem", "stanzas", "completion_tokens")
    for r in registry:
        attempts = history.get(r["id"], [])
        if not attempts or not any(a["review"] for a in attempts):
            continue
        # A proposed revision only takes effect after a second, independent review.
        decision = next(a for a in reversed(attempts) if a["review"])
        draft, verdict = decision["draft"], decision["review"]
        reason = filter_reason(r, draft, blocked)
        if not reason and draft.get("prompt_version") != "direct":
            reason = "model_draft_only"
        if not reason and verdict.get("method") != "editor reading":
            reason = "awaiting_direct_editor"
        if not reason and not independent_annotation(draft, verdict):
            reason = "missing_independent_review"
        record = {"id":r["id"], "source_id":r["source_id"], "split":r["split"],
                  "editorial_accept":verdict["accept"], "selected":False,
                  "filter":reason, "attempts":attempts}
        if exclusions and r["id"] in exclusions:
            record["exclusion"] = exclusions[r["id"]]
            record["filter"] = "excluded_after_corpus_review"
        publication.append(record)
        if verdict["accept"] and not record["filter"]:
            eligible[r["split"], r["author_id"]].append((r, draft, verdict, record))
    def select(split, candidate):
        r, draft, _, record = candidate
        if record["selected"]:
            return True
        topic = draft["topic"].strip()
        key = tuple(tokens(topic))
        if key in used:
            record["filter"] = "duplicate_topic"
            return False
        if len(parts[split]) == targets[split]:
            return False
        record["selected"] = True
        used.add(key)
        parts[split].append({k:r[k] for k in source_fields} | {"topic":topic})
        return True

    if priority_ids:
        by_id = {entry[0]["id"]: entry for group in eligible.values() for entry in group}
        for split, ids in priority_ids.items():
            for id_ in ids:
                entry = by_id.get(id_)
                if entry is None or entry[0]["split"] != split or not select(split, entry):
                    raise ValueError(f"Cannot retain previously approved {split} poem {id_}")

    for split in targets:
        authors = sorted((author for (part,author) in eligible if part == split), key=stable)
        # Registry order ranks poems within each author. Cycle through the authors
        # after filtering to avoid concentrating on the most prolific poets.
        rounds = max((len(eligible[split,author]) for author in authors),default=0)
        for index in range(rounds):
            for author in authors:
                group = eligible[split,author]
                if index >= len(group):
                    continue
                select(split, group[index])
    if any(len(parts[k]) != n for k,n in targets.items()):
        raise ValueError(f"Insufficient eligible pairs: { {k:len(v) for k,v in parts.items()} }; target {targets}")
    if {r["author_id"] for r in parts["train"]} & {r["author_id"] for r in parts["validation"]}:
        raise ValueError("Author leaked across splits")
    for split, rows in parts.items():
        dump(dest/f"{split}.jsonl", rows)
    dump(dest/"annotations.jsonl", publication)
    manifest = {"source_doi":DOI,"source_version":"0.0.2","archive_url":URL,
                "archive_md5":MD5,"language_license":"CC-BY-SA-4.0",
                "tokenizer":[QWEN_ID,QWEN_REVISION],"response_limit_with_eos":320,
                "editorially_accepted":sum(row["editorial_accept"] for row in publication),
                "direct_pairs_before_quota":{k:sum(len(group) for (split,_),group in eligible.items()
                                                   if split == k) for k in targets},
                "reviewed_poems":len(publication),"selected_poems":sum(map(len,parts.values())),
                "annotations_sha256":file_hash(dest/"annotations.jsonl"),"splits":{}}
    for split, rows in parts.items():
        manifest["splits"][split] = {"poems":len(rows),"authors":len({r["author_id"] for r in rows}),
            "lengths_lines":dict(sorted(Counter(4*r["stanzas"] for r in rows).items())),
            "sha256":file_hash(dest/f"{split}.jsonl")}
    (dest/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")


def audit(dest, work, *, targets=None, grpo_extra=None):
    """Compare every exported target byte-for-byte to its original stanza/line sequence."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(QWEN_ID, revision=QWEN_REVISION)
    manifest = json.loads((dest/"manifest.json").read_text())
    seen, authors, used = {}, {}, blocked_topics(grpo_extra)
    if file_hash(dest/"annotations.jsonl") != manifest["annotations_sha256"]:
        raise ValueError("Changed annotation ledger")
    ledger = {r["id"]: r for r in load(dest/"annotations.jsonl")}
    with zipfile.ZipFile(archive(work)) as z:
        for split, n in (TARGET if targets is None else targets).items():
            path = dest/f"{split}.jsonl"
            rows = load(path)
            if len(rows) != n or file_hash(path) != manifest["splits"][split]["sha256"]:
                raise ValueError(f"Incorrect row count or content hash: {path}")
            for r in rows:
                orig = extract(json.loads(z.read(f"ru/{r['source_id']}.json")))
                if not orig or any(orig[k] != r[k] for k in ("id","poem","author_id","title")):
                    raise ValueError(f"Target differs from source poem {r['id']}")
                if r["id"] in seen or authors.setdefault(r["author_id"],split) != split:
                    raise ValueError(f"Duplicate ID or author leaked across splits: {r['id']}")
                record = ledger[r["id"]]
                if not record["selected"] or not record["editorial_accept"]:
                    raise ValueError(f"Unreviewed target: {r['id']}")
                attempt = next(a for a in reversed(record["attempts"]) if a["review"])
                decision = attempt["review"]
                if attempt["draft"].get("prompt_version") != "direct" or decision.get("method") != "editor reading":
                    raise ValueError(f"Model-only annotation in the final corpus: {r['id']}")
                if not independent_annotation(attempt["draft"], decision):
                    raise ValueError(f"Missing independent reviewer: {r['id']}")
                if not decision["accept"] or attempt["draft"]["topic"].strip() != r["topic"]:
                    raise ValueError(f"Selected topic differs from editor-approved wording: {r['id']}")
                if not ("topic" in decision or "topic_sha256" in decision):
                    raise ValueError(f"Editorial verdict has no topic snapshot: {r['id']}")
                if decision.get("topic", r["topic"]) != r["topic"]:
                    raise ValueError(f"Editorial snapshot mismatch: {r['id']}")
                if "topic_sha256" in decision and decision["topic_sha256"] != hashlib.sha256(r["topic"].encode()).hexdigest():
                    raise ValueError(f"Editorial digest mismatch: {r['id']}")
                if filter_reason(r, {"topic":r["topic"]}, used):
                    raise ValueError(f"Topic filter failed: {r['id']}")
                length = len(tokenizer.encode(r["poem"],add_special_tokens=False)) + 1
                if length != r["completion_tokens"] or length > 320:
                    raise ValueError(f"Response length mismatch: {r['id']}")
                seen[r["id"]] = r
                used.add(tuple(tokens(r["topic"])))
    if len(deduplicate(seen.values())) != len(seen):
        raise ValueError("Near-duplicate poems found in SFT data")
    print(f"Verified {len(seen)} complete source poems, split/author isolation, annotation and token lengths.",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("candidates", "assemble", "audit"))
    parser.add_argument("--work-dir",type=Path, default=WORK)
    parser.add_argument("--output-dir",type=Path, default=DEST)
    parser.add_argument("--shard-size",type=int,default=32)
    args = parser.parse_args()
    if args.command == "candidates":
        prepare(args.work_dir, args.shard_size)
    elif args.command == "assemble":
        assemble(args.work_dir, args.output_dir)
    else:
        audit(args.output_dir,args.work_dir)


if __name__ == "__main__":
    main()
