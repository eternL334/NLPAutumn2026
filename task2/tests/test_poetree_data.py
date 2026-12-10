"""Regression cases for defects observed during the PoeTree import and topic review."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_poetree import annotation_history, assemble, deduplicate, dump, extract, filter_reason, load
from prepare_poetree_v4 import CELLS, extract as extract_stanzas, quotas


LINES = ["Весна пришла в пустынный сад.", "В траве зажглись огни росы.",
         "Огни дрожат и шелестят.", "И птицы будят все леса."]


def source(lines):
    return {"id": "test-poem", "duplicate": False, "author": {"name": "Example", "wiki": "Q1"},
            "title": "Светлый сад", "source": {"corpus": "rpc"},
            "body": [{"id": i, "stanza_id": i // 4, "text": text, "part": False}
                     for i, text in enumerate(lines)]}


class PoeTreeDataTests(unittest.TestCase):
    def test_quatrain_in_long_poem_keeps_source_stanza_id_and_author_split(self):
        long_poem = source(LINES * 4)
        long_poem["body"][0]["part"] = True
        stanzas = list(extract_stanzas(long_poem))
        self.assertEqual([r["stanza_id"] for r in stanzas], [1, 2, 3])
        self.assertEqual(len({r["id"] for r in stanzas}), 3)
        self.assertEqual(len({r["split"] for r in stanzas}), 1)
        self.assertTrue(all(r["poem"] == "\n".join(LINES) and not r["whole_poem"] for r in stanzas))

    def test_form_quota_respects_cell_sizes_and_total(self):
        counts = dict(zip(CELLS, (100, 25, 16, 9, 4, 1), strict=True))
        allocation = quotas(counts, 80)
        self.assertEqual(sum(allocation.values()), 80)
        self.assertTrue(all(0 < allocation[c] <= counts[c] for c in CELLS))
        self.assertEqual(allocation[CELLS[-1]], 1)
        self.assertEqual(quotas(counts, sum(counts.values())), counts)

    def test_whole_poem_and_source_line_order(self):
        r = source(LINES)
        self.assertEqual(extract(r)["poem"], "\n".join(LINES))
        r["author"] = [{"name": "one"}, {"name": "two"}]
        self.assertIsNone(extract(r))
        self.assertIsNone(extract(source(LINES[:3])))
        r = source(LINES)
        r["body"][1]["part"] = True
        self.assertIsNone(extract(r))

    def test_ambiguous_linebreak_and_copy(self):
        row = extract(source(LINES))
        proposal = {"topic": "Весенняя роса в саду перед рассветом"}
        self.assertFalse(filter_reason(row, proposal, set()))
        row["poem"] = row["poem"].replace("пришла", "пришла /")
        self.assertEqual(filter_reason(row, proposal, set()), "ambiguous_line_break")
        row = extract(source(LINES))
        self.assertEqual(filter_reason(row, {"topic": "Весна пришла в пустынный сад"},set()),"copied_five_words")

    def test_near_duplicates_removed_before_author_split(self):
        a = extract(source(LINES))
        b = {**a, "id": "another", "author_id":"Q2",
             "poem":a["poem"].replace("Весна","Зима",1)}
        self.assertEqual(deduplicate([a,b]), [a])

    def test_correction_requires_review_of_its_exact_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            dump(work/"topics"/"t.jsonl", [{"id":"p","topic":"Старая тема"}])
            dump(work/"reviews"/"t.jsonl", [{"id":"p","topic":"Старая тема","accept":False,"reason":"Неверно"}])
            dump(work/"topics-revised"/"t.jsonl", [{"id":"p","topic":"Совершенно новая тема"}])
            first, revised = annotation_history(work,work)["p"]
            self.assertFalse(first["review"]["accept"])
            self.assertIsNone(revised["review"])
            dump(work/"reviews-revised"/"t.jsonl", [{"id":"p","topic":"Старая тема","accept":True,"reason":"OK"}])
            with self.assertRaisesRegex(ValueError,"different topic"):
                annotation_history(work,work)


    def test_published_ledger_replays_selection_without_agents(self):
        with tempfile.TemporaryDirectory() as tmp, patch("prepare_poetree.TARGET", {"train":1,"validation":1}):
            root = Path(tmp)
            registry = []
            for i, split in enumerate(("train","train","train","validation")):
                raw = source(LINES)
                raw["id"] = f"p{i}"
                raw["author"] = {"name":f"Poet {split}","wiki":f"Q{split}"}
                row = extract(raw)
                row.update(split=split,completion_tokens=25,order=i)
                registry.append(row)
            dump(root/"live/registry.jsonl",registry)
            topics = [{"id":r["id"], "topic":t, "prompt_version":"direct", "author":"writer"} for r,t in zip(registry,
                      ("Роса в зелёном саду", "Первые цветы в саду", "Весенние голоса в саду", "Как просыпается опустевший сад"))]
            dump(root/"live/topics/t.jsonl",topics)
            dump(root/"live/reviews/t.jsonl",[{**r, "accept":True, "reason":"Совпадает",
                  "reviewer":"writer/editor" if i == 1 else "reader",
                  "method": "local model" if i == 0 else "editor reading"} for i,r in enumerate(topics)])
            grpo_topics = root / "extra.jsonl"
            dump(grpo_topics, [{"topic": "Лодка на закате"}])
            assemble(root/"live",root/"published", grpo_extra=grpo_topics)
            ledger=load(root/"published/annotations.jsonl")
            self.assertTrue(ledger[0]["editorial_accept"])
            self.assertFalse(ledger[0]["selected"])
            self.assertEqual(ledger[1]["filter"], "missing_independent_review")
            self.assertTrue(ledger[2]["selected"])
            dump(root/"replay/registry.jsonl",registry)
            dump(root/"reproduced/annotations.jsonl",ledger)
            assemble(root/"replay",root/"reproduced", grpo_extra=grpo_topics)
            for name in ("train.jsonl","validation.jsonl","manifest.json","annotations.jsonl"):
                self.assertEqual((root/"published"/name).read_bytes(),(root/"reproduced"/name).read_bytes())


if __name__ == "__main__":
    unittest.main()
