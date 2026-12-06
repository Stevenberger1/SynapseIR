"""Run controlled failure-identity diagnostics on the seed and FreshStack qrels."""

import hashlib
import io
from collections import Counter

from scripts.audit import CONFIG, FRESHSTACK, TOPICS, fetch
from src.pilot import BM25, RUN, conversation, get_pilot, select_negatives, write

BUDGETS = (2, 4, 6)


def seed_results():
    config, docs, scenarios, judgments = get_pilot()
    index = BM25({d: doc["title"] + "\n" + doc["text"] for d, doc in docs.items()})
    rows = []
    for scenario in scenarios:
        sid = scenario["id"]
        scores = index.score(conversation(scenario, "multi"))
        for budget in BUDGETS:
            selected = select_negatives(judgments[sid], scores, budget, config["seed"])
            def exposure(ids):
                return dict(Counter(key for d in ids for key, cell in judgments[sid][d]["cells"].items()
                                    if cell["label"] != "supported"))
            rows.append({"scenario": sid, "budget": budget, "n2": selected["N2"], "n3": selected["N3"],
                         "n2_exposure": exposure(selected["N2"]), "n3_exposure": exposure(selected["N3"])})
    return rows


def qrel_diagnostic():
    import pyarrow.parquet as pq

    result = {}
    for topic in TOPICS:
        path = f"{topic}/test-00000-of-00001.parquet"
        url = f"https://huggingface.co/datasets/{FRESHSTACK}/resolve/{CONFIG['freshstack_queries']}/{path}"
        rows = pq.read_table(io.BytesIO(fetch(url)), columns=["query_id", "nuggets"]).to_pylist()
        counts = Counter()
        for row in rows:
            n = len(row["nuggets"])
            if not 2 <= n <= 5:
                continue
            positive = [set(need["relevant_corpus_ids"]) for need in row["nuggets"]]
            if not set.intersection(*positive):
                continue
            negative = [set(need["non_relevant_corpus_ids"]) for need in row["nuggets"]]
            judgments = {}
            for d in set.union(*positive):
                supported = sum(d in ids for ids in positive)
                if supported == n:
                    continue
                if not all(d in p or d in q for p, q in zip(positive, negative)):
                    continue
                judgments[d] = {"joint": False, "same_domain": True, "supported": supported,
                                "contradicted": 0, "cells": {
                                    str(i): {"label": "supported" if d in ids else "not_relevant"}
                                    for i, ids in enumerate(positive)}}
            counts["queries_eligible_by_nugget_count_and_full_chunk"] += 1
            # Seeded document ordering isolates selection feasibility from model difficulty.
            scores = {d: int.from_bytes(hashlib.blake2b(f"36:{d}".encode(), digest_size=6).digest())
                      for d in judgments}
            for budget in BUDGETS:
                if len(judgments) < budget:
                    continue
                counts[f"has_{budget}_fully_judged_partial_candidates"] += 1
                selected = select_negatives(judgments, scores, budget, 36)
                counts[f"different_at_{budget}"] += set(selected["N2"]) != set(selected["N3"])
        result[topic] = counts
    return result


if __name__ == "__main__":
    write(RUN / "mining_feasibility.json", {
        "seed_pilot": seed_results(), "freshstack_revision": CONFIG["freshstack_queries"],
        "freshstack": qrel_diagnostic(),
        "freshstack_control": "Seeded document order and fully judged missing nuggets, no learned difficulty score.",
    })
