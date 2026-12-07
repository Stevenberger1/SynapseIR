"""Re-evaluate known scope issues without editing archived training snapshots."""

import json
from collections import Counter

from scripts.build_corpus import fetch
from src.pilot import load, write

OUT = "experiments/accuracy"
REDIS_META = "https://raw.githubusercontent.com/redis/redis/7.2.0/src/commands/xreadgroup.json"
PG_ORDER = "https://www.postgresql.org/docs/17/indexes-ordering.html"


def main():
    from bs4 import BeautifulSoup
    specification = json.loads(fetch(REDIS_META))["XREADGROUP"]
    stream, = [r for r in specification["arguments"] if r["name"] == "streams"]
    if not all(next(x for x in stream["arguments"] if x["name"].casefold() == k)["multiple"] for k in ("key","id")):
        raise ValueError("Expected a verified repeating stream argument")
    page = BeautifulSoup(fetch(PG_ORDER), "html.parser").get_text(" ", strip=True)
    if "only B-tree can produce sorted output" not in page:
        raise ValueError("Expected authoritative PostgreSQL ordering restriction")
    source = load("data/raw/accuracy_technical.json")
    scores = load("experiments/qwen_milestone/mining-expanded-mining.json")["candidate_scores"]
    fixes = {
        ("redis-xreadgroup","redis_multiple_streams"): ("supported",REDIS_META,"Both stream keys and IDs repeat in the Redis 7.2.0 command specification."),
        ("pg17-brin","pg_sorted"): ("contradicted",PG_ORDER,"PostgreSQL 17 explicitly restricts ordered index output to B-tree."),
    }
    moves, high_risk, affected = [], [], set()
    for case in source["train"]:
        updates = {}
        for (doc,req),(label,url,note) in fixes.items():
            if doc not in case["judgments"] or req not in case["judgments"][doc]["cells"]:
                continue
            cells = case["judgments"][doc]["cells"]
            prior = cells[req]["label"]
            if prior == label:
                continue
            changes = {k:(label if k==req else v["label"]) for k,v in cells.items()}
            jointly = all(v=="supported" for v in changes.values())
            existing_scopes = [set(v["scopes"]) for k,v in cells.items() if k!=req and v["label"]=="supported" and v.get("scopes")]
            jointly &= not existing_scopes or bool(set.intersection(*existing_scopes))
            new_positive = jointly and doc not in case["positive_ids"]
            updates[doc] = changes
            moves.append({"case":case["id"],"document":doc,"requirement":req,"old":prior,"new":label,
                          "new_positive":new_positive,"source":url,"reason":note})
            affected.add(case["id"])
        if case["id"] not in scores:
            continue
        row = scores[case["id"]]
        top = max(row[d] for d in case["positive_ids"])
        for doc,score in row.items():
            if doc in case["positive_ids"] or score<=top:
                continue
            high_risk.append({"case":case["id"],"document":doc,"unknown_remaining":
                "unknown" in (updates.get(doc) or {k:v["label"] for k,v in case["judgments"][doc]["cells"].items()}).values()})
    write(f"{OUT}/supervision_audit.json", {"corrections":moves,"affected_cases":len(affected),
          "new_positive_pairs":sum(r["new_positive"] for r in moves),
          "high_ranked_provisional_nonmatches":len(high_risk),
          "high_ranked_with_unknown_after_review":sum(r["unknown_remaining"] for r in high_risk),
          "transitions":Counter(f"{r['old']}->{r['new']}" for r in moves),
          "policy":"Independent source check preview. The training arms use the original common label set and vary the weight on uncertain candidates."})
    proposals = load("data/next_milestone/scenario_proposals.json")["cases"]
    kept = [p for p in proposals if p["source"] in {"redis","postgresql","scikit_learn"} and len(p["candidate_refs"])>=6]
    write("data/accuracy/prioritized_proposals.json", {"review_queue":kept[:30],"eligible_for_manual_verification":len(kept),
          "status":"Discovery proposals only. No source-level judgments inferred from their shortlists."})


if __name__ == "__main__":
    main()
