import unittest
from collections import Counter

from poetry_rl.forms import FORMS, assign_forms, choose_form, form_kwargs, render_request
from poetry_rl.prosody import analyse, analyse_line, score_metre, score_rhyme
from poetry_rl.reward import target_metrics


class IdentityAccentizer:
    def process_all(self, text):
        return text


class TargetFormTests(unittest.TestCase):
    def test_assignment_is_balanced_and_independent_of_order(self):
        topics = [{"id": str(i), "topic": "тема"} for i in range(32)]
        assigned = assign_forms(topics, 42)
        self.assertEqual(assign_forms(topics[::-1], 42), assigned[::-1])
        counts = Counter(form_kwargs(assigned)["forms"])
        self.assertEqual(set(counts), set(FORMS))
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
        self.assertEqual(choose_form("Старый  мост", 42), choose_form("старый мост", 42))
        self.assertIn("третьей", render_request("Туман", "ямб", "ABAB"))
        self.assertNotIn("Тема", render_request("", "хорей", "AABB"))
        with self.assertRaises(ValueError):
            form_kwargs([{"metre": "ямб"}])

    def test_only_requested_pairs_count_and_missing_pairs_are_zero(self):
        words = ["полос+а", "лес+а", "+ели", "усп+ели"]
        lines = list(map(analyse_line, words))
        aabb, _, _ = score_rhyme(lines, "AABB")
        abab, _, _ = score_rhyme(lines, "ABAB")
        self.assertGreater(aabb, abab)
        _, _, pairs = score_rhyme(lines[:2], "AABB")
        self.assertEqual(len(pairs[0]), 2)
        self.assertEqual(pairs[0][1]["score"], 0)
        self.assertEqual(target_metrics({"line_count": 2, "rhyme_pairs": pairs})["two_rhymes"], 0)

    def test_requested_metre_and_single_quatrain_format(self):
        lines = [analyse_line("Т+ихо в+етер в+еет в п+оле")] * 4
        self.assertGreater(score_metre(lines, "хорей")[0], score_metre(lines, "ямб")[0])
        stanza = "Я пою\nВижу свет\nВдаль иду\nШлю привет"
        def form(text):
            return analyse(text, IdentityAccentizer(), target=("ямб", "ABAB"))[2]
        self.assertEqual(form(stanza), 1)
        self.assertEqual(form(stanza + "\n" + stanza), .5)
        self.assertEqual(form(""), 0)
        self.assertEqual(analyse(stanza + "\n" + stanza, IdentityAccentizer())[2], 1)
