"""Prepare a blind review of model disagreements and preserve source-backed scope corrections."""

from scripts.audit_qwen_failures import ROLLBACK
from scripts.summarize_qwen_research import scope_sensitivity
from src.pilot import load, write
from src.qwen_dataset import DATASET, PHASE
from src.scaling_retrieval import OUT


def main():
    dataset = load(DATASET / "judged_cases.json")
    docs = {doc["id"]: doc for doc in load(DATASET / "source_documents.json")}
    labels = load(PHASE / "nli_reference.json")["predictions"]
    open_rows = []
    for row in labels:
        if row["source_profile"] == row["nli"]:
            continue
        doc, req = row["document"], row["requirement"]
        open_rows.append({"id": f"{doc}:{req}", "source": docs[doc]["source_url"], "version": docs[doc]["version"],
                          "requirement": dataset["requirements"][req], "review": {
                              "status": None, "joint_configuration": None, "evidence": None, "notes": None}})
    write("data/scaling/blind_nli_disagreements.json", {"status": "Independent review pending.", "cases": open_rows})
    corrected = scope_sensitivity(dataset)
    relevant = {r["id"]: r["judgments"]["kube-statefulset"] for r in corrected if "rollback" in r["requirements"]}
    write(OUT / "source_review.json", {"status": "Source-verified corrections and open review points",
          "kubernetes": {"document": "kube-statefulset", "requirement": "rollback", "label": "supported",
              "scope": "rolling", "anchor": ROLLBACK, "source": "https://v1-35.docs.kubernetes.io/docs/concepts/workloads/controllers/statefulset/",
              "updated_judgments": relevant},
          "findings": [
              {"document": "pg17-hash", "requirement": "pg_range", "label": "contradicted",
               "why": "The index type section explicitly limits hash indexes to equality."},
              {"document": "pg17-brin", "requirement": "pg_sorted", "label": "contradicted",
               "source": "https://www.postgresql.org/docs/17/indexes-ordering.html",
               "why": "The ordering chapter says B-tree alone produces sorted output. Carry this evidence into a versioned cross-section label."},
              {"document": "redis-xreadgroup", "requirement": "redis_multiple_streams", "label": "supported",
               "source": "https://redis.io/docs/latest/commands/xreadgroup/",
               "why": "The command syntax allows repeated stream keys. Its pinned narrative omits that syntax, so add versioned command metadata before using the corrected cell for training."},
              {"document": "redis-xautoclaim", "requirement": "redis_bounded_id", "label": "unknown",
               "why": "A scan start cursor does not establish an arbitrary lower and upper range for reading entries."},
              {"document": "redis-xack", "requirement": "redis_block", "label": "unknown",
               "why": "Acknowledgment and group bookkeeping provide no evidence of waiting for new work."}
          ], "remaining_blind_cells": len(open_rows),
          "protocol": "Existing training inputs remain immutable for the scheduler comparison. Corrections are tracked separately."})


if __name__ == "__main__":
    main()
