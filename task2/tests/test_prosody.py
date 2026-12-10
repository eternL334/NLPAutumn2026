"""Small deterministic tests for known failure modes. No model download is needed."""

import json
import unittest

from poetry_rl.controls import CONTROLS
from poetry_rl.prosody import analyse, analyse_line, clean_accents, rhyme_pair, score_metre, score_rhyme
from poetry_rl.reward import aggregate_reward, extract_poem, repetition_penalty, reward_spec, score_batch


class EchoAccentizer:
    def process_all(self, text):
        return text


class ConstantJudge:
    def score(self, topics, poems):
        return [(0.8, 0.6)] * len(topics)


class ProsodyTests(unittest.TestCase):
    def test_accent_notation_and_monosyllables(self):
        self.assertEqual(analyse_line("в дорог+их очк+ах").stress, (0, 0, 1, 0, 1))
        self.assertIsNone(analyse_line("незнакомое").ending)
        self.assertEqual(clean_accents("мо+й ёж и е\u0308лка со сто́йкой"), "мой ёж и ёлка со стойкой")

    def test_phonetic_rhyme(self):
        def pair(a, b):
            return rhyme_pair(analyse_line(a).ending, analyse_line(b).ending)
        self.assertGreater(pair("дор+ога", "трев+ога"), 0.9)
        self.assertGreater(pair("пруд", "прут"), 0.9)
        self.assertGreater(pair("весн+а ли", "сосн+а ли"), 0.9)
        self.assertLess(pair("гроз+а", "вод+а"), 0.5)
        self.assertEqual(pair("м+ука", "рук+а"), 0.)
        self.assertEqual(pair("дор+ога", "Дор+ога!"), 0.)

    def test_common_metre_and_matched_syllable_count(self):
        good = ["В пол+ях темн+еет полос+а", "В окн+е мельк+ают +ели",
                "Наз+ад лет+ят в огн+ях лес+а", "А мы усн+уть усп+ели"]
        bad = ["Тёмная в п+оле полос+а", "М+имо мельк+ают +ели",
               "Там прон+осятся вдаль лес+а", "Мы подрем+ать усп+ели"]
        a, b = ([analyse_line(x) for x in poem] for poem in (good, bad))
        self.assertEqual([len(x.stress) for x in a], [len(x.stress) for x in b])
        high, chosen = score_metre(a)
        self.assertEqual(chosen["metre"], "ямб")
        self.assertEqual(chosen["feet"], [4, 3])
        self.assertGreater(high, score_metre(b)[0])
        self.assertEqual(len(chosen["line_fit"]), 4)

    def test_rhyme_requires_two_pairs(self):
        words = ["полос+а", "+ели", "лес+а", "усп+ели"]
        complete, schemes, pairs = score_rhyme([analyse_line(w) for w in words])
        self.assertEqual(schemes, ["ABAB"])
        self.assertEqual([p["lines"] for p in pairs[0]], [[1, 3], [2, 4]])
        words[-1] = "сон"
        partial, _, _ = score_rhyme([analyse_line(w) for w in words])
        self.assertLess(partial, complete)
        self.assertLessEqual(partial, 0.5)

    def test_stanza_length_and_repeat_penalty(self):
        for n in (4, 8, 12):
            self.assertEqual(analyse("\n".join(["снег"] * n), EchoAccentizer())[2], 1)
        self.assertEqual(analyse("снег\nлёд\nночь", EchoAccentizer())[2], 0.8)
        self.assertEqual(repetition_penalty("Снег идёт!\nснег идет"), 1)
        self.assertGreater(repetition_penalty("Тихо бьёт прибой о камень.\nТихо бьёт прибой о берег."), 0)
        self.assertEqual(repetition_penalty("ветер стукнул в мою калитку"), 0)

    def test_reasoning_and_invalid_responses(self):
        self.assertEqual(extract_poem("<think>мысль</think>Снег идёт."), "Снег идёт.")
        self.assertEqual(extract_poem("<think>мысль"), "")
        rows = score_batch(["осень"] * 3, ["", "<think>ветер", "123!"], EchoAccentizer(), None)
        self.assertEqual([r["reward"] for r in rows], [0, 0, 0])

    def test_formula_for_mixed_batch(self):
        poems = ["Кот уснул\nСнег идёт\nПёс вздохнул\nЛёд плывёт", ""]
        row, empty = score_batch(["зима"] * 2, poems, EchoAccentizer(), ConstantJudge())
        m, h = row["M"], row["H"]
        expected = row["F"] * (1 - 0.5 * row["D"]) * (0.5 + 0.5 * min(m, 0.6))
        expected *= 0.45 * m + 0.20 * h + 0.175 * (0.8 + 0.6)
        self.assertAlmostEqual(row["reward"], expected)
        self.assertEqual((row["T"], row["C"]), (0.8, 0.6))
        self.assertEqual(empty["reward"], 0)

    def test_v1_matches_archived_score_and_is_default(self):
        # First completion on train-103 in the original pilot.
        components = dict(M=0.43962229847448064, H=0.3075224389868416,
                          T=0.757220447063446, C=0.49995914101600647, F=1., D=0.)
        self.assertEqual(aggregate_reward(components), 0.3450349601138138)
        self.assertEqual(aggregate_reward(components, "v1"), aggregate_reward(components))

    def test_v2_symmetry_and_per_component_slopes(self):
        row = dict(M=0.2, H=0.8, T=0.3, C=0.6, F=0.4, D=0.5)
        score = aggregate_reward(row, "v2")
        self.assertAlmostEqual(score, 0.4895)
        self.assertAlmostEqual(score, aggregate_reward({**row, "M": row["H"], "H": row["M"]}, "v2"))
        slopes = {"M": 0.4, "H": 0.4, "T": 0.075, "C": 0.075, "F": 0.03, "D": -0.02}
        for key, slope in slopes.items():
            with self.subTest(key=key):
                increased = {**row, key: row[key] + 0.1}
                self.assertAlmostEqual(aggregate_reward(increased, "v2") - score, slope * 0.1)
        self.assertEqual(aggregate_reward(dict(M=1, H=1, T=1, C=1, F=1, D=0), "v2"), 1)

    def test_versions_in_mixed_batch(self):
        topics = ["зима"] * 3
        texts = ["Кот уснул\nСнег идёт\nПёс вздохнул\nЛёд плывёт", "", "<think>снег"]
        original = score_batch(topics, texts, EchoAccentizer(), ConstantJudge(), reward_version="v1")
        for version in ("v2", "v3"):
            with self.subTest(version=version):
                rows = score_batch(topics, texts, EchoAccentizer(), ConstantJudge(), reward_version=version)
                for old, new in zip(original, rows, strict=True):
                    self.assertEqual({k: v for k, v in old.items() if k != "reward"},
                                     {k: v for k, v in new.items() if k != "reward"})
                    self.assertEqual(new["reward"], aggregate_reward(old, version))
                self.assertNotEqual(original[0]["reward"], rows[0]["reward"])
                self.assertEqual([r["reward"] for r in rows[1:]], [0, 0])
                self.assertEqual(score_batch(["зима"], ["123!"], None, None, version)[0]["reward"], 0)

    def test_v3_weights(self):
        row = dict(M=0, H=0, T=0, C=0, F=0.5, D=1)
        self.assertAlmostEqual(aggregate_reward(row, "v3"), 0.05)
        for key, weight in dict(M=.3, H=.3, T=.1, C=.1, F=.1, D=-.1).items():
            with self.subTest(key=key):
                change = -.5 if key == "D" else .5
                modified = {**row, key: row[key] + change}
                self.assertAlmostEqual(aggregate_reward(modified, "v3"), .05 + weight * change)
        self.assertAlmostEqual(aggregate_reward(dict(M=1, H=1, T=1, C=1, F=1, D=0), "v3"), 1)

    def test_v4_topic_and_coherence_only_scale_prosody(self):
        row = dict(M=1, H=0.5, T=0, C=0, F=0.6, D=0.2)
        for topic, coherence, gate in ((0, 0.25, 0.5), (0.25, 0.75, 0.6),
                                       (1, 0, 0.6), (0.5, 0.5, 0.75), (0.75, 1, 1)):
            with self.subTest(topic=topic, coherence=coherence):
                sample = dict(row, T=topic, C=coherence)
                expected = gate * (0.45 + 0.45 * 0.5) + 0.05 * 0.6 + 0.05 * 0.8
                self.assertAlmostEqual(aggregate_reward(sample, "v4"), expected)
                self.assertAlmostEqual(aggregate_reward(dict(sample, M=0.5, H=1), "v4"), expected)
                self.assertAlmostEqual(aggregate_reward(dict(sample, M=0, H=0), "v4"), 0.07)
        self.assertAlmostEqual(aggregate_reward(dict(row, F=1, D=1, M=0, H=0), "v4"), 0.05)
        self.assertEqual(aggregate_reward(dict(row, F=0, T=1, C=1), "v4"), 0)
        self.assertAlmostEqual(aggregate_reward(dict(M=1, H=1, T=1, C=1, F=1, D=0), "v4"), 1)

    def test_v4_batch_reports_the_gate_used_for_each_poem(self):
        rows = score_batch(["зима"] * 2, ["Снег идёт", ""], EchoAccentizer(), ConstantJudge(), "v4")
        # T=.8 and C=.6 map to factors 1 and .85 respectively.
        self.assertAlmostEqual(rows[0]["G"], 0.88)
        self.assertAlmostEqual(rows[0]["reward"], rows[0]["G"] * 0.45 * (rows[0]["M"] + rows[0]["H"])
                               + 0.05 * rows[0]["F"] + 0.05 * (1 - rows[0]["D"]))
        self.assertEqual((rows[1]["G"], rows[1]["reward"]), (0.5, 0.0))

    def test_reward_spec_and_version_validation(self):
        weights = {"M": 0.4, "H": 0.4, "T": 0.075, "C": 0.075, "F": 0.03, "1-D": 0.02}
        self.assertEqual(json.loads(json.dumps(reward_spec("v2")))["weights"], weights)
        self.assertEqual(reward_spec()["version"], "v1")
        with self.assertRaises(ValueError):
            score_batch([], [], None, None, "unknown")

    def test_control_set_balanced(self):
        rows = [json.loads(line) for line in CONTROLS.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len({r["id"] for r in rows}), 32)
        for dim in "MHTC":
            self.assertEqual(sum(r["dimension"] == dim for r in rows), 8)
        for row in rows:
            self.assertNotEqual(row["better"], row["worse"])


if __name__ == "__main__":
    unittest.main()
