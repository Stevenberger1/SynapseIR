"""Compare an observed-turn passage selector with the existing diversified selector."""

from itertools import zip_longest

from src.accuracy_train import inputs
from src.completion_eval import EXTRA, FOCUSED
from src.evidence_context import coherent_passages, normalized, observed_queries
from src.optimization_retrieval import corpus
from src.pilot import BM25, load, order, write


def focused(text, title, observed, budget=4000):
    blocks = coherent_passages(text, limit=520)
    if not blocks:
        return title
    index = BM25(dict(enumerate(blocks)))
    topic, needs = observed_queries(observed)
    queries = [*needs, topic + " " + " ".join(needs)]
    ranks = [order(index.score(query))[:6] for query in queries]
    picked = [title]
    seen = set()
    used = len(title)
    for layer in zip_longest(*ranks):
        for position in layer:
            if position is None or position in seen or used + len(blocks[position]) + 2 > budget:
                continue
            seen.add(position)
            picked.append(blocks[position])
            used += len(blocks[position]) + 2
    return "\n\n".join(picked)


def main():
    parents, fingerprint = corpus()
    original, docs, _ = inputs(True)
    queries = {row["id"]: row["queries"][0] for cases in original["evaluation"].values() for row in cases}
    queries.update({row["id"]: row["queries"][0] for row in load("data/learning/development_open.json")["cases"]})
    rows = []
    source_anchor_hits = 0
    for row in load(EXTRA)["context"]:
        rendered = []
        for ident, evidence in zip(row["ids"], row["evidence"], strict=True):
            if ident in docs:
                text, title = docs[ident]["text"], docs[ident]["title"]
            else:
                parts = parents[ident]
                title, text = parts[0]["title"], "\n\n".join(r["text"] for r in parts)
            original_text = normalized(text)
            source_anchor_hits += sum(normalized(anchor) in original_text for anchor in evidence)
            rendered.append(focused(text, title, queries[row["id"]]))
        rows.append({**row, "texts": rendered})
    write(FOCUSED, {"focused_context": rows, "corpus_sha256": fingerprint,
                    "anchors_present_in_full_source": source_anchor_hits})
    print(len(rows), source_anchor_hits)


if __name__ == "__main__":
    main()
