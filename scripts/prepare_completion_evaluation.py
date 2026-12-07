"""Prepare shared open pools and evidence-length probes from the archived candidates."""

import hashlib
from collections import Counter

from src.accuracy_train import inputs
from src.completion_eval import EXTRA
from src.evidence_context import choose_context
from src.learning_evaluation import PLAN, balanced_subset
from src.optimization_retrieval import corpus
from src.pilot import load, write
from src.qwen_research import representation


def main():
    parents, fingerprint = corpus()
    ledger = load("experiments/learning/retrieval.json")
    if ledger["corpus_sha256"] != fingerprint:
        raise ValueError("The original pool and corpus fingerprints differ")
    old = load(PLAN)
    originals = {row["id"]: row for row in old["fixed"]}
    dataset, documents, _ = inputs(True)
    conversations = {row["id"]: row["queries"][0] for rows in dataset["evaluation"].values() for row in rows}
    known_cases = {row["id"]: row for rows in dataset["evaluation"].values() for row in rows}
    conversations.update({row["id"]: row["queries"][0] for row in load("data/learning/development_open.json")["cases"]})
    catalog = {}

    def full(doc):
        if doc in documents:
            return documents[doc]
        if doc not in catalog:
            rows = parents[doc]
            catalog[doc] = {"title": rows[0]["title"], "text": "\n\n".join(r["text"] for r in rows)}
        return catalog[doc]

    spot = {(r["id"], r["url"]): r["judgment"] for r in load("experiments/learning/open_source_spot_review.json")["cases"]}
    open_rows = ledger["predictions"]
    deeper = {row["id"] for row in balanced_subset(open_rows, 32)}
    open_plan = []
    for row in open_rows:
        sid = row["id"]
        depth = 50 if sid in deeper else 20
        observed = conversations[sid]
        query, = representation(observed, "consolidated")
        ids = row["urls"][:depth]
        open_plan.append({"id": sid, "family": row["family"], "split": row["split"], "query": query,
                          "answerable": bool(row["positives"]), "positives": row["positives"], "ids": ids, "depth": depth,
                          "states": {url: {"state": row["state_by_url"][url], "spot_review": spot.get((sid, url)),
                                           "coverage": 1. if url in row["positives"] else None} for url in ids},
                          "texts": [choose_context(full(url), observed, diversified=True, budget=1600) for url in ids]})

    context = []
    for row in balanced_subset([r for r in old["fixed"] if r["id"] in conversations], 28):
        observed = conversations[row["id"]]
        texts = [choose_context(full(doc), observed, diversified=True, budget=6200) for doc in row["ids"]]
        anchored = []
        for doc, text in zip(row["ids"], texts, strict=True):
            cells = known_cases.get(row["id"], {}).get("judgments", {}).get(doc, {}).get("cells", {})
            evidence = [cell["evidence"]["text"] for cell in cells.values() if isinstance(cell.get("evidence"), dict)
                        and cell["evidence"].get("text")]
            anchored.append(evidence)
        context.append({**row, "texts": texts, "evidence": anchored})
    payload = {"corpus_sha256": fingerprint, "context": context, "open": open_plan}
    extra = EXTRA
    write(extra, payload)
    manifest = {"open_cases": len(open_plan), "depth_counts": Counter(row["depth"] for row in open_plan),
                "context_cases": [r["id"] for r in context], "corpus_sha256": fingerprint,
                "artifact_sha256": hashlib.sha256(extra.read_bytes()).hexdigest()}
    write("experiments/completion/evaluation_protocol.json", manifest)
    print(manifest)


if __name__ == "__main__":
    main()
