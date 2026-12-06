import unittest

from scripts.procis_milestone import npdcg, positive_links
from src.milestone import DATA, OUT, build, visible_passage
from src.milestone_models import schedule
from src.pilot import load


class MilestoneTests(unittest.TestCase):
    def test_split_and_dataset_rebuild(self):
        _, _, docs, train, dev, _ = build()
        saved = load(DATA / "scenarios.json")
        self.assertEqual(train, saved["train"])
        self.assertEqual(dev, saved["development"])
        self.assertEqual(saved["final_test"], [])
        training = {d for s in train for d in s["candidate_ids"]}
        development = {d for s in dev for d in s["candidate_ids"]}
        self.assertFalse(training & development)
        self.assertFalse({docs[d]["sha256"] for d in training} & {docs[d]["sha256"] for d in development})

    def test_equal_training_budgets_and_negative_strata(self):
        data = load(DATA / "scenarios.json")
        cases = {s["id"]: s for s in data["train"]}
        ran = load(OUT / "deberta.json")
        schedule_rows = schedule(list(cases.values()), 114, data["seed"])
        self.assertEqual(ran["schedule"], schedule_rows)
        for name, result in ran["conditions"].items():
            self.assertEqual(result["updates"], 38)
            self.assertEqual(len(result["pairs"]), 114)
            for task, scheduled in zip(result["pairs"], schedule_rows, strict=True):
                self.assertEqual((task["scenario"], task["variant"], task["positive"]),
                                 (scheduled["scenario"], scheduled["variant"], scheduled["positive"]))
                case = cases[task["scenario"]]
                self.assertEqual(task["negative"], case["negatives"][name][scheduled["negative_slot"]])
        for case in cases.values():
            def strata(method):
                return sorted((j["supported"], j["contradicted"])
                              for d in case["negatives"][method] if (j := case["judgments"][d]))
            self.assertEqual(strata("N2"), strata("N3"))

    def test_all_rankers_score_the_same_declared_candidate_sets(self):
        cases = {s["id"]: set(s["candidate_ids"]) for s in load(DATA / "scenarios.json")["development"]}
        models = [load(OUT / (name + ".json")) for name in ("bm25", "bge", "qwen-reranker", "qwen-4b")]
        models.extend(load(OUT / "deberta.json")["conditions"].values())
        for model in models:
            for row in model["predictions"]:
                self.assertEqual(set(row["ranking"]), cases[row["scenario"]])
                self.assertEqual(set(row["scores"]), cases[row["scenario"]])

    def test_context_selector_uses_query_and_document_only(self):
        doc = {"title": "Controller", "text": ("availability " * 100) + ("uncommon search term " * 120)}
        first = visible_passage(doc, "uncommon search term", width=120, count=1)
        self.assertIn("uncommon search term", first)
        self.assertNotIn("availability", first)

    def test_procis_weak_label_cutoff_and_time_discount(self):
        record = {"thread": [{"wiki_links": ["Old_topic"]}, {"wiki_links": ["Old topic", "New"]},
                             {"wiki_links": ["Future"]}]}
        self.assertEqual(positive_links(record, 2), {"new"})
        ideal = npdcg([(["a"], [("a", 2)])])
        late = npdcg([(["b"], [("a", 2)]), (["a"], [])])
        self.assertEqual(ideal, 1)
        self.assertGreater(late, 0)
        self.assertLess(late, ideal)


if __name__ == "__main__":
    unittest.main()
