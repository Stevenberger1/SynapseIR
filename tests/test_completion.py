import unittest

from scripts.summarize_completion import calibrate, contrast_metrics
from src.completion import negative_pairs, verified_negative


class CompletionTests(unittest.TestCase):
    def test_balancing_selects_disjoint_failed_requirements(self):
        def judgment(a, b):
            return {"contradicted": (a == "contradicted") + (b == "contradicted"), "supported": (a == "supported") + (b == "supported"),
                    "cells": {"a": {"label": a}, "b": {"label": b}}}
        case = {"positive_ids": ["positive"], "judgments": {
            "first": judgment("contradicted", "supported"),
            "second": judgment("contradicted", "supported"),
            "other": judgment("supported", "contradicted"),
            "unclear": judgment("supported", "unknown"),
            "empty": {"contradicted": 0, "cells": {}},
        }}
        self.assertFalse(verified_negative(case, "unclear"))
        self.assertFalse(verified_negative(case, "empty"))
        self.assertEqual(negative_pairs(case, ["first", "second", "other", "unclear"]),
                         (("first", "second"), ("first", "other")))

    def test_calibration_does_not_use_held_out_family_scores(self):
        def row(family, can_answer, score):
            return {"family": family, "answerable": can_answer, "known_full_at_1": can_answer,
                    "ranking": ["document"], "scores": {"document": score}}
        examples = [row("a", True, 4), row("a", False, .1), row("b", True, 8), row("b", False, 1)]
        thresholds = calibrate(examples)["threshold_per_excluded_family"]
        self.assertEqual(thresholds, {"a": 1, "b": .1})

    def test_reversal_requires_success_in_both_directions(self):
        def row(suffix, full, first):
            return {"family": "sample", "id": f"sample-{suffix}", "known_full_at_1": full,
                    "top_state": "positive" if full else "incompatible", "ranking": [first]}
        out = contrast_metrics([row("a", True, "yes"), row("b", False, "yes"), row("paraphrase", True, "yes")])
        self.assertEqual(out["pairs"], 1)
        self.assertEqual(out["both_directions_correct"], 0)
        self.assertEqual(out["correct_paraphrase_top"], 1)


if __name__ == "__main__":
    unittest.main()
