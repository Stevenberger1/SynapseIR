import unittest

from scripts.expand_devbase import eligible
from scripts.freeze_reviewed_test import require_case, source_key
from src.context_experiment import NEXT
from src.evidence_context import choose_context, coherent_passages, observed_queries, visible_evidence
from src.milestone import DATA
from src.pilot import load
from src.within_domain import CASES_PATH, DOC_PATH


class NextMilestoneTests(unittest.TestCase):
    def test_section_boundaries_and_query_control(self):
        text = "# First\n\nRead size limits here.\n\n# Second\n\nRemote schedule information here."
        sections = coherent_passages(text, limit=80)
        self.assertEqual(sections, ["First\nRead size limits here.", "Second\nRemote schedule information here."])
        q = "Dana: We need the schedule.\nAmir: Please include this. Remote schedule information."
        self.assertEqual(observed_queries(q), ("We need the schedule.", ["Remote schedule information."]))
        context = choose_context({"title": "A", "text": text}, q, diversified=True, budget=50)
        self.assertIn("Remote schedule information", context)
        self.assertNotIn("Read size limits", context)
        self.assertEqual(visible_evidence(context, {"cells": {
            "schedule": {"evidence": {"text": "Remote  schedule information"}}}}), {"schedule": True})

    def test_index_host_filters(self):
        self.assertTrue(eligible("redis", "https://redis.io/docs/latest/commands/"))
        self.assertFalse(eligible("redis", "https://notredis.io/docs/latest/commands/"))
        self.assertFalse(eligible("redis", "https://redis.io/docs/latest/commands/?q=copy"))

    def test_context_reranks_identical_candidate_sets(self):
        cases = {s["id"]: set(s["candidate_ids"]) for s in load(DATA / "scenarios.json")["development"]}
        for filename in ("context_qwen.json", "context_qwen-wide.json", "context_encoder.json"):
            for outcome in load(NEXT / filename)["conditions"].values():
                for row in outcome["predictions"]:
                    self.assertEqual(set(row["ranking"]), cases[row["scenario"]])
        qwen = load(NEXT / "context_qwen.json")
        self.assertEqual(len(qwen["prior_failures"]), 7)
        self.assertEqual(len(load(NEXT / "qwen_source_reaudit.json")["failures"]), 7)

    def test_within_domain_sources_and_proposals_stay_disjoint(self):
        old = [*load("data/processed/documents.json"), *load(DATA / "source_documents.json")]
        new = load(DOC_PATH)
        self.assertFalse({source_key(d["url"]) for d in old} & {source_key(d["url"]) for d in new})
        self.assertEqual(load(CASES_PATH)["test"], [])
        rows = load("data/next_milestone/scenario_proposals.json")["cases"]
        self.assertTrue(all(row["split"] == "unassigned" and "judgments" not in row for row in rows))
        for row in rows:
            candidates = row["candidate_refs"]
            self.assertTrue(2 <= len(candidates) <= 6)
            self.assertEqual(len({c["url"] for c in candidates}), len(candidates))

    def test_review_freeze_rejects_invalid_independence_and_evidence(self):
        case = {"author": "A", "reviewers": ["A", "B"], "adjudicator": "C",
                "conversation": "A new topic", "requirements": ["a", "b"], "judgments": []}
        with self.assertRaisesRegex(ValueError, "independent author"):
            require_case(case, set(), set(), set())
        case["reviewers"] = ["B", "D"]
        row = {"source_url": "https://example.com/doc", "source_family_url": "https://example.com/family",
               "text": "evidence", "joint": False, "requirements": {
                   "a": {"label": "supported", "evidence": "invented"}, "b": {"label": "unknown"}}}
        case["judgments"] = [row, {**row, "source_url": "https://example.com/doc2"}]
        with self.assertRaisesRegex(ValueError, "verbatim"):
            require_case(case, set(), set(), set())
        row["requirements"]["a"]["evidence"] = "evidence"
        with self.assertRaisesRegex(ValueError, "No-answer cases"):
            require_case(case, set(), set(), set())


if __name__ == "__main__":
    unittest.main()
