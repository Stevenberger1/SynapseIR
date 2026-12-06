"""Analyze failure co-occurrence and propose real, unlabeled mining candidates."""

import itertools
import json
from collections import Counter, defaultdict

from src.context_experiment import NEXT
from src.milestone import DATA, OUT
from src.pilot import BM25, ROOT, load, order, rrf, write


def diagnose():
    cases = load(DATA / "scenarios.json")["train"]
    run = load(OUT / "deberta.json")
    a, b = (run["conditions"][k]["pairs"] for k in ("N2", "N3"))
    contrasts = Counter(x["scenario"] for x, y in zip(a, b, strict=True) if x["negative"] != y["negative"])
    rows = []
    for case in cases:
        def failure(d):
            return tuple(r for r, cell in case["judgments"][d]["cells"].items() if cell["label"] != "supported")

        def stratum(d):
            return len(failure(d)), case["judgments"][d]["contradicted"]

        target = Counter(stratum(d) for d in case["negatives"]["N2"])
        partial = [d for d, j in case["judgments"].items() if 0 < j["supported"] < len(j["cells"]) and stratum(d) in target]
        feasible = [docs for docs in itertools.combinations(partial, len(case["negatives"]["N2"]))
                    if Counter(stratum(d) for d in docs) == target]
        masks = {tuple(sorted(failure(d) for d in docs)) for docs in feasible}
        original = case["negatives"]["N2"]
        balanced = case["negatives"]["N3"]
        rows.append({"case": case["id"], "domain": case["domain"], "requirements": case["requirements"],
                     "eligible_partial_count": len(partial), "matched_subsets": len(feasible),
                     "distinct_matched_mask_patterns": len(masks),
                     "n2_failure_masks": [failure(d) for d in original],
                     "n3_failure_masks": [failure(d) for d in balanced],
                     "changed_training_pairs": contrasts[case["id"]]})
    write(NEXT / "sampling_cooccurrence.json", {
        "cases": len(rows), "pairs_per_condition": len(a), "changed_pairs": sum(contrasts.values()),
        "cases_single_feasible_failure_pattern": sum(r["distinct_matched_mask_patterns"] == 1 for r in rows),
        "cases_where_selected_failure_masks_differ": sum(sorted(r["n2_failure_masks"]) != sorted(r["n3_failure_masks"])
                                                          for r in rows), "details": rows,
    })


def propose():
    sections = defaultdict(dict)
    with (ROOT / "data/raw/next_devbase_sections.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            sections[row["source"]][row["id"]] = row
    topics = load("configs/proposal_topics.json")
    proposals, stats = [], Counter()
    for source, menus in topics.items():
        candidates = sections[source]
        if not candidates:
            continue
        idx = BM25({d: row["title"] + "\n" + row["text"] for d, row in candidates.items()})
        for topic, *requirements in menus:
            profile = {r: idx.score(r) for r in requirements}
            topic_scores = idx.score(topic)
            for size in (2, 3):
                for required in itertools.combinations(requirements, size):
                    candidate_scores = rrf([topic_scores, *(profile[r] for r in required)])
                    picked = {}
                    for d in order(candidate_scores):
                        row = candidates[d]
                        picked.setdefault(row["url"], row)
                        if len(picked) == 6:
                            break
                    case_id = f"{source}-proposal-{stats[source] + 1:03d}"
                    proposals.append({"id": case_id, "source": source, "topic": topic, "requirements": list(required),
                        "candidate_refs": [{"id": r["id"], "url": r["url"], "title": r["title"]} for r in picked.values()],
                        "status": "unjudged candidate discovery", "split": "unassigned"})
                    stats[source] += 1
    write("data/next_milestone/scenario_proposals.json", {"cases": proposals, "count_by_source": stats,
          "method": "Task-first requirement combinations with lexical topic and per-requirement candidate fusion.",
          "validation_status": "No positive, negative or scope label inferred. Cluster source families and review before split assignment."})
    print(f"Prepared {len(proposals)} unlabeled scenario proposals across {len(stats)} sources.")


if __name__ == "__main__":
    diagnose()
    propose()
