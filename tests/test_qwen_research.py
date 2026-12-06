import unittest

from src.pilot import BM25, load, order
from src.procis_learning import ndcg_at_5
from src.qwen_dataset import DATASET
from src.qwen_mining import missing, select
from src.qwen_research import epoch_size, nested_schedule, representation
from src.scaling_conversation import decode_reply, stage_queries
from src.scaling_retrieval import SectionBM25, make_result, page_key, parent_ranking, version_alias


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

    def test_schedule_covers_variants_negatives_and_positives_independently(self):
        cases = [{"id": f"example-{i}", "queries": ["a", "b"], "positive_ids": ["p"]} for i in range(5)]
        cases[0]["positive_ids"] = ["p", "q", "r"]
        total = epoch_size(cases)
        self.assertEqual(total, 11)
        schedule = nested_schedule(cases, total, 42)
        self.assertEqual(schedule, nested_schedule(cases, total, 42))
        self.assertNotEqual(schedule, nested_schedule(cases, total, 7))
        self.assertEqual(schedule[:8], nested_schedule(cases, 8, 42))
        self.assertEqual({case[0] for case in schedule[:5]}, {case["id"] for case in cases})
        for case in cases:
            rows = [r for r in schedule if r[0] == case["id"]]
            self.assertEqual({r[1] for r in rows}, {0, 1})
            self.assertEqual({r[2] for r in rows}, {0, 1})
            self.assertEqual({r[3] for r in rows}, set(range(len(case["positive_ids"]))))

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
        for arm in ("Q1", "Q2", "Q3", "Q4", "Q5"):
            self.assertEqual(len(set(result[arm])), 2)
            self.assertNotIn("pos", result[arm])
        self.assertEqual([len(missing(case, d)) for d in result["Q2"]], [len(missing(case, d)) for d in result["Q3"]])
        self.assertNotEqual(result["Q2"], result["Q3"])
        self.assertEqual(result["Q4"][0], "n4")
        self.assertIn("n4", result["Q5"])
        self.assertTrue(result["diagnostics"]["q5_matches_q4_strata"])

    def test_speaker_and_decomposition_are_derived_from_observed_turns(self):
        q = "Noa: Looking for a job controller.\nLior: Please include this. Retry interrupted tasks."
        self.assertEqual(representation(q, "single_speaker")[0],
                         "Dana: Looking for a job controller.\nDana: Please include this. Retry interrupted tasks.")
        self.assertEqual(representation(q, "decomposition"), ["Looking for a job controller.\nRetry interrupted tasks."])
        self.assertEqual(ndcg_at_5(["good", "bad"], {"good": 2}), 1.0)

    def test_open_retrieval_distinguishes_version_alias_and_unjudged_pages(self):
        known = "https://v1-35.docs.kubernetes.io/docs/path/"
        alias = "https://kubernetes.io/docs/path/"
        other = "https://kubernetes.io/docs/other/"
        case = {"id": "case", "positive_ids": ["d"], "candidate_ids": ["d"]}
        universe = {page_key(alias), page_key(other)}
        row = make_result(case, {"d": {"url": known}}, [alias, other], universe, "dev",
                          {version_alias(url) for url in universe})
        self.assertEqual(row["states"], ["version_alias", "unjudged"])
        self.assertFalse(row["exact_available"])
        self.assertTrue(row["alias_available"])
        texts = {"s1": "pods jobs", "s2": "pods pods jobs", "s3": "jobs job", "s4": "unrelated"}
        self.assertEqual(order(SectionBM25(texts).score("jobs pods")), order(BM25(texts).score("jobs pods"))[:-1])
        sections = {"s1": {"url": alias}, "s2": {"url": alias}, "s3": {"url": other}}
        self.assertEqual(parent_ranking(SectionBM25(texts).score("jobs pods"), sections, 2), ["s2", "s3"])

    def test_stage_aware_scoring_keeps_short_queries_together(self):
        self.assertEqual(stage_queries("topic", ["a", "b", "c"], "whole"), ["whole"])
        self.assertEqual(stage_queries("topic", list("abcdefg"), "whole"),
                         ["topic a b c", "topic d e", "topic f g"])
        self.assertIsNone(decode_reply('{"query":"q","requirements":"wrong"}'))
        self.assertEqual(decode_reply('{"query":" q ","requirements":[" a "]}'), {"query": "q", "requirements": ["a"]})


if __name__ == "__main__":
    unittest.main()
