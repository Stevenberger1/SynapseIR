"""Measure what pending labels can change in the archived open experiment."""

from collections import Counter
from hashlib import sha256

from src.pilot import ROOT, load, write

OUT = "experiments/final_checks/open_audit.json"
REVIEW = "data/final_checks/open_source_review.json"
OPEN_PLAN = "data/raw/completion_evaluation.json"
WORKSHEET = "data/raw/final_open_blind_evidence.json"


def prepare_worksheet(packet, evaluation):
    passages = {case: dict(zip(row["ids"], row["texts"], strict=True)) for case, row in evaluation.items()}
    batches = [[{"case": row["case"], "conversation": row["conversation"], "candidates": [
        {"source_url": url, "archived_selected_passage": passages[row["case"]][url],
         "label": None, "evidence": None} for url in row["source_urls"]]} for row in batch] for batch in packet["batches"]]
    write(WORKSHEET, {"status": "Pending independent review. The passages are excerpts from the archived reranker input. Consult each complete source and record version, scope and evidence.",
                      "plan_sha256": sha256((ROOT / OPEN_PLAN).read_bytes()).hexdigest(), "batches": batches})


def audit():
    packet = load("data/completion/blind_open_completion.json")
    blind = {(case["case"], url) for batch in packet["batches"] for case in batch for url in case["source_urls"]}
    evaluation = {row["id"]: row for row in load(OPEN_PLAN)["open"]}
    prior = {(r["id"], r["url"]): r["judgment"] for r in load("experiments/learning/open_source_spot_review.json")["cases"]}
    newer = {}
    for row in load(REVIEW)["judgments"]:
        key = row["case"], row["url"]
        if key not in blind or key in newer or not row["evidence"]:
            raise ValueError(f"Invalid source check: {key}")
        newer[key] = row["label"]

    def verdict(case, url, use_new):
        state = evaluation[case]["states"][url]["state"]
        label = newer.get((case, url)) if use_new else None
        label = label or prior.get((case, url), state)
        if label in {"positive", "verified_positive", "fully_satisfies"}:
            return 1, 1
        if label in {"verified_partial", "incompatible"}:
            return 0, 0
        return 0, 1

    firsts = {}
    for size in ("compact", "4b"):
        for kind in ("pretrained", "adapted"):
            tag = f"{kind}-{size}"
            predictions = [row for file in sorted((ROOT / "experiments/completion").glob(f"open-{tag}-shard*-eval.json"))
                           for row in load(file)["predictions"]]
            if len(predictions) != len(evaluation) or {r["id"] for r in predictions} != set(evaluation):
                raise ValueError(f"Incomplete archived predictions for {tag}")
            firsts[tag] = {r["id"]: r["depths"]["20"]["ranking"][0] for r in predictions if r["depths"]["20"]["answerable"]}
    counts, paired = {}, {}
    for use_new in (False, True):
        scope = "including_new_source_checks" if use_new else "archived_source_checks"
        counts[scope] = {}
        for tag, rows in firsts.items():
            bounds = [verdict(case, url, use_new) for case, url in rows.items()]
            counts[scope][tag] = {"answerable": len(rows), "source_supported": sum(x for x, _ in bounds),
                                  "unknown": sum(y - x for x, y in bounds), "possible_full": [sum(v) for v in zip(*bounds)]}
        paired[scope] = {}
        for size in ("compact", "4b"):
            a, b = (firsts[f"{kind}-{size}"] for kind in ("pretrained", "adapted"))
            if a.keys() != b.keys():
                raise ValueError("Answerable cohorts differ")
            lower = upper = supported_delta = 0
            changed = 0
            pending = []
            for case, first in a.items():
                if first == b[case]:
                    continue
                changed += 1
                aa = verdict(case, first, use_new)
                bb = verdict(case, b[case], use_new)
                supported_delta += bb[0] - aa[0]
                lower += bb[0] - aa[1]
                upper += bb[1] - aa[0]
                if aa[0] != aa[1] or bb[0] != bb[1]:
                    pending.append(case)
            paired[scope][size] = {"rank_one_document_changes": changed, "source_supported_delta": supported_delta,
                                   "possible_delta_cases": [lower, upper], "changed_cases_with_unknown_labels": pending}
    prepare_worksheet(packet, evaluation)
    return {"scope": "Top 20, fixed archived predictions, source checks only. Bounds vary unresolved labels while canceling shared top recommendations.",
            "review_packet_pairs": len(blind), "new_source_review": dict(Counter(newer.values())),
            "independently_adjudicated_here": 0, "rank_one": counts, "paired": paired}


if __name__ == "__main__":
    result = audit()
    write(OUT, result)
    print(result["rank_one"])
    print(result["paired"])
