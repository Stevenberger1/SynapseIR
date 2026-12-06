import unittest

from src.optimization_data import flips
from src.optimization_rank import grade, group_ids
from src.optimization_retrieval import ranked, views


class OptimizationTests(unittest.TestCase):
    def test_exact_dense_parent_aggregation_and_query_independent_views(self):
        self.assertEqual(list(ranked([.2, .9, .8, .5], ["a", "a", "b", "c"], 2)), ["a", "b"])
        docs = [{"title": "One page", "text": t} for t in ("first", "second", "third")]
        self.assertEqual(len(views(docs, "sections")), 3)
        self.assertEqual(len(views(docs, "parents")), 2)
        self.assertIn("third", views(docs, "parents")[1])

    def test_requirement_flip_preserves_the_query_except_for_one_requirement(self):
        left = {"id": "a", "candidate_ids": ["x", "y"], "requirements": ["common", "old"],
                "positive_ids": ["x"], "queries": ["Dana: Common\nLee: A"],
                "judgments": {"y": {"contradicted": 1}}}
        right = {"id": "b", "candidate_ids": ["y", "x"], "requirements": ["new", "common"],
                 "positive_ids": ["y"], "queries": ["Dana: Common\nLee: B"],
                 "judgments": {"x": {"contradicted": 0}}}
        r, = flips([left, right], {"old": "Lee: A", "new": "Lee: B"})
        self.assertEqual(r["queries"], ["Dana: Common\nLee: A", "Dana: Common\nLee: B"])
        self.assertEqual(r["reversing_docs"], ["x", "y"])
        self.assertTrue(r["contains_explicit_contradiction"])

    def test_group_excludes_known_positives_from_negatives_and_penalizes_joint_failure(self):
        case = {"id": "example", "positive_ids": ["a","b"], "requirements": ["x","y"],
                "baseline_scores": {"a": 1, "b": 5, "c": 4, "d": 0}, "judgments": {
                    "c": {"supported": 2, "contradicted": 0}, "d": {"supported": 1, "contradicted": 0},
                }}
        self.assertEqual(group_ids(case), ["a","b","c","d"])
        self.assertEqual(grade(case, "c"), 0)
        self.assertEqual(grade(case, "d"), .3)
        with self.assertRaises(ValueError):
            group_ids(case, "b")


if __name__ == "__main__":
    unittest.main()
