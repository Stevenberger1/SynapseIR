"""Build matched requirement flips from existing source-backed judgments."""

from collections import Counter, defaultdict
from itertools import combinations

from .pilot import load, order, write
from .qwen_research import data_sources

OUT = "experiments/optimization"


def flips(cases, requirements):
    groups = defaultdict(list)
    for case in cases:
        groups[tuple(sorted(case["candidate_ids"]))].append(case)
    opposite = []
    for group in groups.values():
        for left, right in combinations(sorted(group, key=lambda c: c["id"]), 2):
            left_needs, right_needs = set(left["requirements"]), set(right["requirements"])
            old, new = left_needs - right_needs, right_needs - left_needs
            if len(old) != 1 or len(new) != 1 or not (left_needs & right_needs):
                continue
            if not left["positive_ids"] or not right["positive_ids"] or set(left["positive_ids"]) & set(right["positive_ids"]):
                continue
            old, = old
            new, = new
            source = left["queries"][0]
            if source.count(requirements[old]) != 1:
                continue
            switched = source.replace(requirements[old], requirements[new], 1)
            selected = [min(left["positive_ids"]), min(right["positive_ids"])]
            explicit = any(j["contradicted"] for j in (left["judgments"][selected[1]], right["judgments"][selected[0]]))
            opposite.append({"id": f"{left['id']}--{right['id']}", "domain": left.get("domain", "kubernetes"),
                             "source_cases": [left["id"], right["id"]], "changed_requirement": [old, new],
                             "queries": [source, switched], "candidate_ids": sorted(group[0]["candidate_ids"]),
                             "positive_ids": [left["positive_ids"], right["positive_ids"]],
                             "reversing_docs": selected, "contains_explicit_contradiction": explicit})
    return opposite


def main():
    data, documents = data_sources("expanded")
    train = data["train"]
    dev = [case for rows in data["evaluation"].values() for case in rows]
    result = {side: flips(cases, data["requirements"]) for side, cases in (("train", train), ("development", dev))}
    train_ids = {p for rows in train for p in rows["candidate_ids"]}
    eval_ids = {p for rows in dev for p in rows["candidate_ids"]}
    if train_ids & eval_ids:
        raise ValueError("Training and development share source documents")
    occurrences = Counter(d for c in train for d in set(c["candidate_ids"]))
    families = Counter((documents[d].get("family") or documents[d]["url"]) for d in train_ids)
    pool_counts = Counter(tuple(sorted(c["candidate_ids"])) for c in train)
    diagnostics = {"scenarios": len(train), "requirements": len({r for c in train for r in c["requirements"]}),
                   "docs": len(train_ids), "families": len(families), "documents_per_family": families,
                   "candidate_pools": len(pool_counts), "pool_sizes_by_reuse": sorted(pool_counts.values(), reverse=True),
                   "most_reused_docs": occurrences.most_common(10), "domains": Counter(c["domain"] for c in train),
                   "eligible_flips": {k: len(v) for k, v in result.items()},
                   "flips_with_contradiction": {k: sum(r["contains_explicit_contradiction"] for r in v) for k,v in result.items()}}
    write(f"{OUT}/data_audit.json", diagnostics)
    write("data/optimization/counterfactuals.json", result)
    write("data/optimization/blind_counterfactual_review.json", {
        "cases": [{"id": row["id"], "queries": row["queries"],
                   "candidate_urls": sorted(documents[d]["url"] for d in row["candidate_ids"])}
                  for side in result.values() for row in side],
        "status": "Provisional source-backed flips. Independent review pending."})
    by_id = {c["id"]: c for c in train}
    flagged = []
    mined = load("experiments/qwen_milestone/mining-expanded-mining.json")["candidate_scores"]
    for sid, row in mined.items():
        case = by_id[sid]
        threshold = max(row[d] for d in case["positive_ids"])
        for doc in order(row):
            if doc in case["positive_ids"] or row[doc] <= threshold:
                continue
            cells = case["judgments"][doc]["cells"]
            flagged.append((row[doc]-threshold, sid, doc, cells))
    used, priority = set(), []
    for margin, sid, doc, cells in sorted(flagged, key=lambda row: -row[0]):
        for req, label in cells.items():
            if label["label"] != "unknown" or (doc, req) in used:
                continue
            used.add((doc,req))
            priority.append({"case": sid, "document": doc, "source_url": documents[doc]["url"],
                             "requirement": data["requirements"][req], "label": None, "evidence": None})
            break
        if len(priority) == 20:
            break
    write("data/optimization/blind_high_score_nonmatches.json", {
        "cases": priority, "status": "High-ranked training candidates with uncertain source labels. Independent review pending."})
    write(f"{OUT}/negative_risk.json", {"negatives_above_every_positive": len(flagged),
          "scenarios_affected": len({r[1] for r in flagged}), "documents_affected": len({r[2] for r in flagged}),
          "contain_contradiction": sum(any(c["label"]=="contradicted" for c in r[3].values()) for r in flagged),
          "contain_unknown": sum(any(c["label"]=="unknown" for c in r[3].values()) for r in flagged),
          "blind_review_cells": len(priority)})


if __name__ == "__main__":
    main()
