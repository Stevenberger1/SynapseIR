import unittest

from src.pilot import load
from src.procis_learning import ndcg_at_5
from src.qwen_dataset import DATASET
from src.qwen_mining import missing, select
from src.qwen_research import nested_schedule, representation


class QwenResearchTests(unittest.TestCase):
    def test_expanded_scenarios_use_distinct_holdout_candidates(self):
        dataset = load(DATASET / "judged_cases.json")
        train = dataset["train"]
        ids = [case["id"] for case in train]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(case["positive_ids"] for case in train))
        train_documents = {d for case in train for d in case["candidate_ids"]}
        eval_documents = {d for group in dataset["evaluation"].values() for case in group for d in case["candidate_ids"]}
        self.assertFalse(train_documents & eval_documents)

    def test_schedule_is_deterministic_and_uses_each_case_in_first_pass(self):
        cases = [{"id": f"example-{i}", "queries": ["a", "b"]} for i in range(5)]
        schedule = nested_schedule(cases, 8, 42)
        self.assertEqual(schedule, nested_schedule(cases, 8, 42))
        self.assertEqual({case[0] for case in schedule[:5]}, {case["id"] for case in cases})
        self.assertTrue(all((variant, slot) == (0, 0) for _, variant, slot in schedule[:5]))
        self.assertTrue(all((variant, slot) == (1, 1) for _, variant, slot in schedule[5:]))

    def test_mined_positives_are_excluded_and_ablation_matches_strata(self):
        case = {
            "requirements": ["a", "b", "c"], "positive_ids": ["pos"],
            "baseline_scores": {"pos": 5, "n1": 4, "n2": 3, "n3": 2, "n4": 1},
            "judgments": {
                d: {"supported": 3 - len(absent), "contradicted": 0,
                    "cells": {r: {"label": "unknown" if r in absent else "supported"} for r in "abc"}}
                for d, absent in {"pos": "", "n1": "a", "n2": "a", "n3": "b", "n4": "bc"}.items()
            },
        }
        result = select(case, {"pos": 5, "n1": 4, "n2": 3, "n3": 2, "n4": 7})
        for arm in ("Q1", "Q2", "Q3", "Q4"):
            self.assertEqual(len(set(result[arm])), 2)
            self.assertNotIn("pos", result[arm])
        self.assertEqual([len(missing(case, d)) for d in result["Q2"]], [len(missing(case, d)) for d in result["Q3"]])
        self.assertNotEqual(result["Q2"], result["Q3"])
        self.assertEqual(result["Q4"][0], "n4")

    def test_speaker_and_decomposition_are_derived_from_observed_turns(self):
        q = "Noa: Looking for a job controller.\nLior: Please include this. Retry interrupted tasks."
        self.assertEqual(representation(q, "single_speaker")[0],
                         "Dana: Looking for a job controller.\nDana: Please include this. Retry interrupted tasks.")
        self.assertEqual(representation(q, "decomposition"), ["Looking for a job controller.\nRetry interrupted tasks."])
        self.assertEqual(ndcg_at_5(["good", "bad"], {"good": 2}), 1.0)


if __name__ == "__main__":
    unittest.main()
