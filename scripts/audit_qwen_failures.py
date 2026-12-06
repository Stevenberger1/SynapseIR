"""Record source checks and the effect of a provisional evidence correction."""

from src.context_experiment import NEXT
from src.milestone import DATA, OUT
from src.milestone_models import scores_artifact
from src.pilot import annotation, load, write

ROLLBACK = "kubectl rollout undo statefulset/webapp --to-revision=3"


def main():
    data = load(DATA / "scenarios.json")
    checkpoint = load(OUT / "qwen-reranker.json")
    context = load(NEXT / "context_qwen.json")
    docs = {d["id"]: d for d in load(DATA / "source_documents.json")}
    cfg = load("configs/milestone.json")
    corrected = cfg["kubernetes_coverage"]
    corrected["rollback"]["kube-statefulset"] = ["supported", ROLLBACK, "rolling"]
    failures = []
    rescored = []
    for case, pred in zip(data["development"], checkpoint["predictions"], strict=True):
        if case["id"] != pred["scenario"]:
            raise ValueError("Historical prediction order mismatch")
        updated = {d: {**annotation(case["requirements"], docs[d], corrected), "same_domain": True}
                   for d in case["candidate_ids"]}
        rescored.append({**case, "judgments": updated})
        if pred["metrics"]["full_at_1"]:
            continue
        top = pred["ranking"][0]
        failures.append({"scenario": case["id"], "winner": top, "requirements": case["requirements"],
                         "previous_winner_labels": pred["metrics"]["top_misses"],
                         "source_reaudit_winner": updated[top],
                         "prior_positive_evidence_visibility": {
                             r["document"]: r["evidence"] for r in context["visibility"]
                             if r["scenario"] == case["id"] and r["layout"] == "previous_windows" and r["known_positive"]
                         }})
    revisions = scores_artifact(rescored, [row["scores"] for row in checkpoint["predictions"]])
    write(NEXT / "qwen_source_reaudit.json", {"failures": failures, "provisional_correction": {
        "document": "kube-statefulset", "url": docs["kube-statefulset"]["url"], "requirement": "rollback",
        "before": "unknown", "proposed": "supported", "scope": "rolling", "verbatim_command": ROLLBACK},
        "corrected_metrics": revisions["summary"], "human_adjudication": "pending",
        "method": "Recomputed metrics on unchanged predictions to isolate one source-backed correction."})


if __name__ == "__main__":
    main()
