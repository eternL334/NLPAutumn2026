import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from poetry_rl.evaluation import evaluate_pipeline, import_pipeline_reviews
from poetry_rl.models import FINAL_GENERATION, QWEN_ID, QWEN_REVISION


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


class TestPipelineEvaluation(unittest.TestCase):
    def test_three_policies_generate_once_paired_deltas_copy_checks_and_review(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            corpus, out = root / "sft-train.jsonl", root / "eval"
            write_jsonl(corpus, [{"poem": "Белый снег\nТихий снег"}])
            poems = {"base": "lakes", "sft": "Белый снег\nТихий снег", "grpo": "Белый снег\nНовая строка"}
            for split, count in (("train", 1), ("validation", 2), ("test", 2)):
                write_jsonl(root / f"{split}.jsonl", [
                    {"id": f"{split}{i}", "family": f"{split}{i}", "genre": "лирика", "topic": f"{split} река {i}"}
                    for i in range(count)
                ])
            for name in ("sft", "grpo"):
                directory = root / name
                directory.mkdir()
                (directory / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": QWEN_ID}))
                (directory / "poetry_experiment.json").write_text(json.dumps(
                    {"generator": [QWEN_ID, QWEN_REVISION], "system_prompt": "общий промпт"}))
                (directory / "adapter_model.safetensors").write_bytes(name.encode())

            def load(path, *, model_id, system_prompt):
                self.assertEqual((model_id, system_prompt), (QWEN_ID, "общий промпт"))
                return "base" if path is None else path.name

            def score(topics, raw, accentizer, judge, reward_version):
                self.assertEqual(reward_version, "v2")
                rewards = {poem: i / 2 for i, poem in enumerate(poems.values())}
                return [dict(M=0, H=0, T=0, C=0, D=0, F=1, reward=rewards[poem], poem=poem) for poem in raw]

            def sample(policy, topics, seeds, *, generation_kwargs):
                self.assertEqual(generation_kwargs, FINAL_GENERATION)
                return [poems[policy]] * len(topics)

            args = ("test", root / "sft", root / "grpo", out, root, corpus)
            with patch("poetry_rl.evaluation.load_generator", side_effect=load) as loads, \
                    patch("poetry_rl.evaluation.generate", side_effect=sample), \
                    patch("poetry_rl.evaluation.make_accentizer"), patch("poetry_rl.evaluation.load_judge"), \
                    patch("poetry_rl.evaluation._release_memory"), patch("poetry_rl.evaluation.score_batch", side_effect=score):
                report = evaluate_pipeline(*args, generation_kwargs=FINAL_GENERATION)
                self.assertEqual(report, evaluate_pipeline(*args, generation_kwargs=FINAL_GENERATION))
                self.assertEqual(json.loads((out / "manifest.json").read_text())["generation"], FINAL_GENERATION)
                with self.assertRaisesRegex(ValueError, "settings changed"):
                    evaluate_pipeline(*args)
                self.assertEqual(loads.call_count, 3)
                self.assertEqual(report["generations"], 12)
                for key in ("sft_minus_base", "grpo_minus_sft"):
                    self.assertEqual(report["paired"][key]["reward"], {"delta": .5, "ci95": [.5, .5]})
                self.assertEqual(report["means"]["sft"]["copied_train_poem"], 1)
                self.assertEqual(report["means"]["grpo"]["train_line_fraction"], .5)
                self.assertEqual(report["means"]["base"]["foreign_letters"], 1)
                self.assertEqual(report["means"]["grpo"]["bigram_distance"], 0)

                for packet in ("blind-1.jsonl", "blind-2.jsonl"):
                    public = [json.loads(s) for s in (out / packet).read_text().splitlines()]
                    self.assertEqual(len(public), 4)
                    self.assertEqual(set(public[0]), {"pair_id", "topic", "A", "B"})
                key = [json.loads(s) for s in (out / "blind_key.jsonl").read_text().splitlines()]
                ratings = [dict(pair_id=r["pair_id"], winner="tie", score_A=1, score_B=1, reason="оба черновики")
                           for r in key]
                path = root / "ratings.jsonl"
                write_jsonl(path, ratings)
                reviews = import_pipeline_reviews(out, path)
                self.assertEqual(reviews["comparisons"]["grpo_minus_sft"]["counts"]["grpo"],
                                 {"readable_or_better": 4, "ready": 0, "total": 4})
                write_jsonl(path, ratings[:-1])
                with self.assertRaisesRegex(ValueError, "exactly one"):
                    import_pipeline_reviews(out, path)
                write_jsonl(corpus, [{"poem": "Другой текст"}])
                with self.assertRaisesRegex(ValueError, "settings changed"):
                    evaluate_pipeline(*args, generation_kwargs=FINAL_GENERATION)


if __name__ == "__main__":
    unittest.main()
