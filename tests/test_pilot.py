import hashlib
import unittest

from src.pilot import (
    ROOT, RUN, annotation, conversation, evaluate, evidence_span, get_pilot, load, select_negatives,
)
from src.procis import prefix_before_turn
from src.language_model import answer_token_ids, dialogue_issues, parse_subqueries, parse_turns
from src.lora_smoke import verify_pair_fit


class PilotTests(unittest.TestCase):
    def test_evidence_preserves_original_whitespace_and_offsets(self):
        text = "One two\n    three four"
        span = evidence_span(text, "two three")
        self.assertEqual(span["text"], "two\n    three")
        self.assertEqual(text[span["start"]:span["end"]], span["text"])
        with self.assertRaises(ValueError):
            evidence_span(text, "absent")

    def test_joint_scope_and_missing_evidence(self):
        doc = {"id": "d", "text": "elastic net uses saga. lbfgs uses l2 only."}
        coverage = {
            "elastic": {"d": ["supported", "elastic net uses saga", "saga"]},
            "solver": {"d": ["supported", "lbfgs uses l2 only", "lbfgs"]},
            "other": {},
        }
        judgment = annotation(["elastic", "solver"], doc, coverage)
        self.assertEqual(judgment["supported"], 2)
        self.assertFalse(judgment["joint"])
        self.assertTrue(evaluate(["d"], {"d": judgment})["top_joint_failure"])
        coverage["solver"]["d"] = ["contradicted", "lbfgs uses l2 only", "lbfgs"]
        judgment = annotation(["elastic", "solver", "other"], doc, coverage)
        self.assertEqual(judgment["contradicted"], 1)
        self.assertEqual(judgment["cells"]["other"]["label"], "unknown")

    def test_pilot_pair_changes_the_positive(self):
        _, _, scenarios, judgments = get_pilot()
        parent = "preload-vector-index"
        counterfactual = parent + "-counterfactual"
        self.assertTrue(judgments[parent]["pg-hnsw"]["joint"])
        self.assertFalse(judgments[counterfactual]["pg-hnsw"]["joint"])
        self.assertTrue(judgments[counterfactual]["pg-ivfflat"]["joint"])
        scenario = scenarios[0]
        single = [turn.split(": ", 1)[1] for turn in conversation(scenario, "single").splitlines()]
        multi = [turn.split(": ", 1)[1] for turn in conversation(scenario, "multi").splitlines()]
        self.assertEqual(single, multi)

    def test_balanced_selects_diverse_failure_under_equal_strata(self):
        def judge(fail):
            return {"joint": False, "same_domain": True, "contradicted": 0, "supported": 1,
                    "cells": {r: {"label": "unknown" if r == fail else "supported"} for r in "ab"}}
        result = select_negatives({d: judge(f) for d, f in zip("xyz", "aab")}, {"x": 3, "y": 2, "z": 1}, 2, 1)
        self.assertEqual(result["N2"], ["x", "y"])
        self.assertEqual(result["N3"], ["x", "z"])

    def test_sampler_can_replace_first_control(self):
        requirements = "abcd"
        def judge(misses):
            return {"joint": False, "same_domain": True, "contradicted": 0, "supported": 2,
                    "cells": {r: {"label": "unknown" if r in misses else "supported"} for r in requirements}}
        selections = select_negatives(
            {d: judge(m) for d, m in {"x": "ab", "y": "ac", "z": "bd"}.items()},
            {"x": 3, "y": 2, "z": 1}, 2, 1,
        )
        self.assertEqual(selections["N2"], ["x", "y"])
        self.assertEqual(selections["N3"], ["y", "z"])

    def test_long_conversation_and_empty_ranking(self):
        scenario = {"topic": "Opening", "messages": ["Need"] * 5}
        self.assertEqual(len(conversation(scenario, "multi").splitlines()), 6)
        _, _, _, judgments = get_pilot()
        metrics = evaluate([], judgments["forest-oob"])
        self.assertEqual(metrics["candidate_recall"], 0)
        self.assertEqual(metrics["full_at_1"], 0)
        self.assertIsNone(metrics["coverage_at_1"])
        self.assertEqual(evaluate([], {})["known_positives"], 0)

    def test_real_configuration_and_regressor_near_miss(self):
        _, _, _, judgments = get_pilot()
        regressor = judgments["forest-oob"]["RandomForestRegressor"]
        self.assertEqual(regressor["supported"], 3)
        self.assertEqual(regressor["cells"]["classifier"]["label"], "contradicted")
        self.assertFalse(regressor["joint"])
        incompatible = judgments["solver-lbfgs-elastic"]["LogisticRegression"]
        self.assertEqual(incompatible["supported"], 3)
        self.assertFalse(incompatible["joint"])
        self.assertTrue(judgments["solver-saga-elastic"]["LogisticRegression"]["joint"])

    def test_procis_cutoff_does_not_expose_future_or_metadata(self):
        record = {"post": {"author": "A", "title": "title", "text": "opening"},
                  "thread": [{"author": "B", "text": "first"}, {"author": "C", "text": "future"}],
                  "wiki_links": ["leaked target"]}
        prefix = prefix_before_turn(record, 2)
        self.assertEqual([turn["text"] for turn in prefix], ["title\nopening", "first"])
        with self.assertRaises(ValueError):
            prefix_before_turn(record, 3)

    def test_saved_prediction_integrity(self):
        config, docs, _, judgments = get_pilot()
        manifest = load("data/manifests/corpus.json")
        pools = load(RUN / "candidates.json")
        self.assertEqual(set(docs), set(manifest))
        for doc_id, doc in docs.items():
            self.assertEqual(hashlib.sha256(doc["text"].encode()).hexdigest(), manifest[doc_id]["sha256"])
        for path in (ROOT / RUN).glob("*.json"):
            for prediction in load(path).get("predictions", []):
                scenario = prediction["scenario"]
                ranking = prediction["ranking"]
                with self.subTest(run=path.name, scenario=scenario, method=prediction["method"]):
                    self.assertEqual(len(ranking), config["pool_size"])
                    self.assertEqual(len(set(ranking)), len(ranking))
                    if "reranker" in prediction["method"]:
                        self.assertEqual(set(ranking), set(pools[scenario]))
                    for key, value in evaluate(ranking, judgments[scenario]).items():
                        saved = prediction["metrics"][key]
                        if isinstance(value, float):
                            self.assertAlmostEqual(value, saved, places=12)
                        else:
                            self.assertEqual(value, saved)

    def test_review_packet_and_matched_selection(self):
        _, docs, scenarios, _ = get_pilot()
        packet = load("data/processed/human_review.json")
        self.assertEqual({r["scenario"] for r in packet}, {s["id"] for s in scenarios})
        for row in packet:
            self.assertEqual({candidate["id"] for candidate in row["candidates"]}, set(docs))
            self.assertTrue(all(candidate["text"] for candidate in row["candidates"]))
            self.assertEqual(row["annotations"], [])
        for methods in load(RUN / "negatives.json").values():
            self.assertEqual(methods["N2"]["strata"], methods["N3"]["strata"])

    def test_generation_rejects_short_or_duplicated_output(self):
        self.assertIsNone(parse_turns("Dana: Example.\nAmir: Example.\nNoa: Example."))
        self.assertEqual(parse_subqueries("- select a CPU classifier\n- support independently weighted classes"),
                         ["select a CPU classifier", "support independently weighted classes"])
        self.assertEqual(parse_subqueries("select a CPU classifier\nselect a CPU classifier"), [])
        raw = "Dana: Any ideas?\nAmir: We can use Random Forest.\nNoa: On CPUs?\nAmir: Yes.\nDana: Thanks."
        self.assertEqual(dialogue_issues(raw, ["RandomForestClassifier"], "A CPU classifier"),
                         ["mentions_positive:random forest"])

    def test_chat_answer_token_groups_include_capitalization_and_spaces(self):
        class Tokenizer:
            tokens = {1: "yes", 2: "Yes", 3: " no", 4: "No"}

            def encode(self, text, *, add_special_tokens):
                return [key for key, value in self.tokens.items() if value == text] or [8, 9]

            def decode(self, ids):
                return self.tokens[ids[0]]

        self.assertEqual(answer_token_ids(Tokenizer()), {"yes": [1, 2], "no": [3, 4]})

    def test_pair_fit_gate_rejects_flat_loss_and_missing_head_gradient(self):
        with self.assertRaisesRegex(RuntimeError, "margin"):
            verify_pair_fit([.006, 0], 1, 1)
        with self.assertRaisesRegex(RuntimeError, "scoring-head"):
            verify_pair_fit([3, 0], 1, 0)
        verify_pair_fit([3, 0], 1, .01)


if __name__ == "__main__":
    unittest.main()
