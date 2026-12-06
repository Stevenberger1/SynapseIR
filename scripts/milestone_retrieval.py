"""Evaluate lexical candidate recall through the actual Dev Knowledge Base index."""

from statistics import mean

from src.milestone import DATA, OUT, visible_passage
from src.pilot import BM25, load, order, write


def main():
    backgrounds = load("data/raw/devbase_milestone.json")
    official = load(DATA / "source_documents.json")
    official = {d["id"]: d for d in official if d["domain"] == "kubernetes"}
    index = BM25({d["id"]: d["title"] + "\n" + d["text"] for d in [*backgrounds, *official.values()]})
    cases = load(DATA / "scenarios.json")["development"]
    rows = []
    fully_visible = total_positives = 0
    for case in cases:
        q = case["queries"][0]
        ranking = order(index.score(q))
        positives = set(case["positive_ids"])
        for d in positives:
            passage = " ".join(visible_passage(official[d], q).split())
            evidence = [cell["evidence"]["text"] for cell in case["judgments"][d]["cells"].values()]
            fully_visible += all(" ".join(e.split()) in passage for e in evidence)
            total_positives += 1
        rows.append({"scenario": case["id"], "top_10": ranking[:10],
                     **{f"known_positive_recall_at_{k}": len(positives.intersection(ranking[:k])) / len(positives)
                        for k in (3, 5, 10, 50)}})
    write(OUT / "devbase_retrieval.json", {"background_documents": len(backgrounds),
          "index_documents": len(backgrounds) + len(official), "development": len(rows),
          "fully_visible_positive_pairs": fully_visible, "positive_pairs": total_positives,
          "recall": {k: mean(row[k] for row in rows) for k in rows[0] if k.startswith("known_positive_recall")},
          "predictions": rows, "non_profiled_documents_are_unjudged": True})
    print(f"Evaluated {len(rows)} held-out queries against {len(backgrounds)} actual Dev Knowledge Base documents.")


if __name__ == "__main__":
    main()
