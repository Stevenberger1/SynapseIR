import unittest

from scripts.score_independent_test import blind_plan, compare_to_baseline, evaluate


class IndependentTest(unittest.TestCase):
    def setUp(self):
        self.cases = [
            {"id": "answerable", "conversation": "Lee: We need this.\nJo: It also needs that.", "judgments": [
                {"source_url": "https://example.org/b", "text": "Both.", "joint": True,
                 "requirements": {"this": {"label": "supported"}, "that": {"label": "supported"}}},
                {"source_url": "https://example.org/a", "text": "Just one.", "joint": False,
                 "requirements": {"this": {"label": "supported"}, "that": {"label": "contradicted"}}},
            ]},
        ]
        self.plan = blind_plan(self.cases)
        self.prediction = {
            "plan_sha256": "test-digest", "config": {"scope": "fixed"}, "revision": "pinned-revision",
            "predictions": [{"id": "answerable", "scores": {"https://example.org/a": -1, "https://example.org/b": 1}}],
        }

    def test_plan_hides_outcomes_and_evaluation_restores_them(self):
        row = self.plan["fixed"][0]
        self.assertEqual(row["ids"], ["https://example.org/a", "https://example.org/b"])
        self.assertEqual(row["positives"], [])
        self.assertEqual({item["state"] for item in row["states"].values()}, {"unjudged"})
        report = evaluate(self.cases, self.plan, self.prediction, "test-digest")
        self.assertEqual(report["metrics"]["known_full_at_1"], 1)

    def test_incorrect_plan_and_candidate_pool_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "independent plan"):
            evaluate(self.cases, self.plan, self.prediction, "different-digest")
        del self.prediction["predictions"][0]["scores"]["https://example.org/b"]
        with self.assertRaisesRegex(ValueError, "candidate scores"):
            evaluate(self.cases, self.plan, self.prediction, "test-digest")

    def test_comparison_counts_only_discordant_answerable_cases(self):
        adapted = evaluate(self.cases, self.plan, self.prediction, "test-digest")
        self.prediction["predictions"][0]["scores"]["https://example.org/a"] = 2
        baseline = evaluate(self.cases, self.plan, self.prediction, "test-digest")
        pair = compare_to_baseline(baseline, adapted)
        self.assertEqual((pair["wins"], pair["losses"], pair["mcnemar_exact_two_sided"]), (1, 0, 1.0))
