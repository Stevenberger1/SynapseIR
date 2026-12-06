"""Measure known-positive retrieval over the section index, outside the fixed pools."""

import json
from collections import Counter
from urllib.parse import urlsplit

from src.pilot import BM25, ROOT, order, write
from src.qwen_dataset import PHASE
from src.qwen_research import data_sources, representation


def parent_key(url):
    parsed = urlsplit(url)
    host = parsed.hostname
    if host and host.endswith(".docs.kubernetes.io"):
        host = "kubernetes.io"
    return host, parsed.path.rstrip("/"), parsed.fragment


def main():
    dataset, docs = data_sources()
    source = ROOT / "data/raw/next_devbase_sections.jsonl"
    with source.open(encoding="utf-8") as stream:
        index = {row["id"]: row for row in map(json.loads, stream)}
    dev = {group: cases for group, cases in dataset["evaluation"].items()}
    eval_ids = {doc for cases in dev.values() for case in cases for doc in case["candidate_ids"]}
    curated = {f"curated-{doc}": docs[doc] for doc in eval_ids}
    results = {}
    for mode, candidates in (("snapshot", index), ("snapshot_with_curated_sources", {**index, **curated})):
        parents = {d: parent_key(row["url"]) for d, row in candidates.items()}
        known = set(parents.values())
        bm25 = BM25({d: row["title"] + "\n" + row["text"] for d, row in sorted(candidates.items())})
        counts, predictions = {}, []
        for group, cases in dev.items():
            stats = Counter(cases=len(cases))
            for case in cases:
                positives = {parent_key(docs[d]["url"]) for d in case["positive_ids"]}
                stats["any_known_positive_indexed"] += bool(positives & known)
                query, = representation(case["queries"][0], "consolidated")
                ordered = {}
                for section in order(bm25.score(query)):
                    ordered.setdefault(parents[section], section)
                    if len(ordered) == 40:
                        break
                result = list(ordered)
                for k in (1, 10, 20, 40):
                    stats[f"known_positive_hit_at_{k}"] += bool(positives & set(result[:k]))
                predictions.append({"scenario": case["id"], "known_positives_indexed": bool(positives & known),
                                    "ranking": [candidates[d]["url"] for d in ordered.values()]})
            counts[group] = stats
        results[mode] = {"sections": len(candidates), "statistics": counts, "predictions": predictions}
    write(PHASE / "open_retrieval.json", {"method": (
        "BM25 over every section with consolidated observed turns; maximum section score per parent. "
        "Known-positive URL hits are a lower bound because additional retrieved documents are unjudged. "
        "Versioned and current Kubernetes documentation match by page path, without asserting identical versions."
    ), "conditions": results})


if __name__ == "__main__":
    main()
