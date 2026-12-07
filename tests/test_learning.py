import unittest

from scripts.audit_learning_labels import relabel
from src.learning import labeled_targets
from src.learning_evaluation import evaluate_ranking, summary


class LearningTests(unittest.TestCase):
    def test_corrected_cell_can_promote_a_candidate_without_erasing_evidence(self):
        criterion = {"label": "supported", "scopes": ["api"], "evidence": "pinned contract"}
        judgment = {"cells": {"a": criterion, "b": {"label": "unknown"}}}
        relabel(judgment, "b", "supported", "https://example.org/source", "Verified behavior")
        self.assertTrue(judgment["joint"])
        self.assertEqual(judgment["joint_scopes"], ["api"])
        self.assertEqual(judgment["cells"]["a"], criterion)
        self.assertEqual(labeled_targets({"positive_ids": ["d"], "requirements": ["a", "b"], "judgments": {"d": judgment}},
                                         ["d"]), ((True,), (1.,), (1.,)))

    def test_open_unknown_top_is_reported_separately_from_incompatibility(self):
        case = {"id": "one", "split": "expanded", "family": "example", "answerable": True,
                "positives": ["good"], "states": {"good": {"state": "positive", "coverage": 1.},
                                                 "unknown": {"state": "unjudged", "coverage": None}}}
        row = evaluate_ranking(case, ["unknown", "good"], {"unknown": 2., "good": 1.})
        stats = summary([row])
        self.assertEqual(stats["known_full_at_1"], 0)
        self.assertEqual(stats["known_hit_at_5"], 1)
        self.assertEqual(stats["known_incompatible_accepts"], 0)
        self.assertEqual(stats["top_states"], {"unjudged": 1})
        self.assertIsNone(stats["coverage_at_1_judged_mean"])


if __name__ == "__main__":
    unittest.main()
