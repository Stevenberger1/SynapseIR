"""Prepare a blind human review packet and a separate independent NLI screen."""

import argparse
from collections import Counter

from .context_experiment import NEXT
from .evidence_context import coherent_passages, visible_evidence
from .milestone import DATA, visible_passage
from .pilot import BM25, load, order, write


def collect():
    data = load(DATA / "scenarios.json")
    docs = {d["id"]: d for d in [*load("data/processed/documents.json"), *load(DATA / "source_documents.json")]}
    unique = {}
    for case in [*data["train"], *data["development"]]:
        for d, judgment in case["judgments"].items():
            for req, cell in judgment["cells"].items():
                unique.setdefault((d, req), cell)
    return data, docs, unique


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--independent-nli", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    data, docs, unique = collect()
    cases = [*data["train"], *data["development"]]
    if not args.independent_nli:
        write("data/next_milestone/blind_review.json", {
            "instructions": [
                "Label each document and requirement as supported, contradicted, or unknown.",
                "Quote the exact supporting or contradicting source span and record its configuration scope.",
                "Judge joint satisfaction separately for each case and candidate. Record explicit requirements omitted from the schema.",
                "Review independently before adjudicating disagreements. The machine screen belongs in a separate packet.",
            ],
            "documents": {d: {k: docs[d][k] for k in ("title", "url", "text")} for d in sorted({d for d, _ in unique})},
            "capabilities": [{"document": d, "requirement": req, "description": data["requirements"][req]}
                             for d, req in sorted(unique)],
            "case_queries": [{"id": s["id"], "observed_dialogue": s["queries"][0],
                              "candidate_ids": sorted(s["candidate_ids"]), "requirements": s["requirements"]} for s in cases],
            "review_status": "awaiting independent human annotation",
        })
        return

    import torch
    import transformers as tr

    torch.set_num_threads(4)
    model_id, rev = load("configs/models.json")["deberta-nli"]
    tokenizer = tr.AutoTokenizer.from_pretrained(model_id, revision=rev)
    if args.device == "cuda" and torch.cuda.device_count() != 1:
        parser.error("Expose exactly one GPU for the NLI screen")
    model = tr.AutoModelForSequenceClassification.from_pretrained(
        model_id, revision=rev, dtype=torch.float16 if args.device == "cuda" else torch.float32,
    ).to(args.device).eval()
    corpus = {}
    for d, _ in unique:
        if d not in corpus:
            sections = dict(enumerate(coherent_passages(docs[d]["text"])))
            corpus[d] = (sections, BM25(sections))
    prepared = []
    for (doc, req), cell in sorted(unique.items()):
        requirement = data["requirements"][req]
        sections, index = corpus[doc]
        chosen = order(index.score(requirement))[:2]
        premise = docs[doc]["title"] + "\n" + "\n".join(sections[i] for i in chosen)
        # The model receives retrieval-selected text, not the previous label or its evidence.
        hypothesis = "This documentation describes a configuration that can " + requirement[0].lower() + requirement[1:]
        prepared.append((doc, req, cell["label"], premise, hypothesis))

    mapping = {"entailment": "supported", "neutral": "unknown", "contradiction": "contradicted"}
    records = []
    with torch.inference_mode():
        for start in range(0, len(prepared), 12):
            batch = prepared[start:start + 12]
            inputs = tokenizer([r[3] for r in batch], [r[4] for r in batch], padding=True,
                               truncation="only_first", max_length=320, return_tensors="pt").to(args.device)
            scores = model(**inputs).logits.float().softmax(-1).tolist()
            for row, p in zip(batch, scores, strict=True):
                guessed = mapping[model.config.id2label[max(range(len(p)), key=p.__getitem__)].lower()]
                records.append({"document": row[0], "requirement": row[1], "curated": row[2],
                                "independent_model": guessed, "confidence": max(p)})
    confusion = Counter(f"{r['curated']}->{r['independent_model']}" for r in records)
    visibility = Counter()
    for case in cases:
        for doc in case["positive_ids"]:
            view = visible_passage(docs[doc], case["queries"][0])
            visibility["positive_pairs"] += 1
            visibility["previous_passages_contain_all_anchor_text"] += all(
                visible_evidence(view, case["judgments"][doc]).values()
            )
    write(NEXT / "independent_label_screen.json", {"model": model_id, "revision": rev, "records": records,
          "cases": len(cases), "capability_cells": len(records), "confusion": confusion, "visibility": visibility,
          "device": args.device,
          "scope": "Automated three-way screen; user or independent reviewer still adjudicates capability and joint scope."})


if __name__ == "__main__":
    main()
